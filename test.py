"""
Q2-Q4: Compress a trained MobileNet-v2 and report accuracy + in-memory compression.

Example (same interface as the template repo):
    python test.py --weight_quant_bits 8 --activation_quant_bits 8
    python test.py --weight_quant_bits 4 --activation_quant_bits 8 --qat_epochs 2 --wandb
"""
import argparse
import json
import os
import time

import torch

from src.data import get_calib_loader, get_loaders
from src.model import mobilenet_v2_cifar
from src.quant import (activation_report, calibrate, check_packing_roundtrip, convert_to_packed,
                       fold_bn, fp32_baseline_bytes, memory_report, qat_finetune, quantize_model)
from src.utils import evaluate, get_device, set_seed

MB = 2 ** 20


def parse_args():
    p = argparse.ArgumentParser(description="Compress MobileNet-v2 (CIFAR-10)")
    p.add_argument("--ckpt", default="./checkpoints/last.pt")
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--weight_quant_bits", type=int, default=8)
    p.add_argument("--activation_quant_bits", type=int, default=8)
    p.add_argument("--first_last_bits", type=int, default=8,
                   help="weight+activation bits of the stem conv and the classifier")
    p.add_argument("--dw_bits", type=int, default=0,
                   help="weight bits of depthwise convs (0 = same as --weight_quant_bits)")
    p.add_argument("--per_channel", type=int, default=1, help="1: per-channel weight scales, 0: per-tensor")
    p.add_argument("--w_clip", choices=["mse", "max"], default="mse")
    p.add_argument("--act_percentile", type=float, default=99.99)
    p.add_argument("--calib_batches", type=int, default=20)
    p.add_argument("--qat_epochs", type=int, default=0, help="quantization-aware fine-tuning epochs")
    p.add_argument("--qat_lr", type=float, default=0.005)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", default="./results")
    p.add_argument("--save_model", action="store_true", help="save the packed model state_dict")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_project", default="mbv2-cifar10-compression")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    os.makedirs(args.out_dir, exist_ok=True)
    wb, ab = args.weight_quant_bits, args.activation_quant_bits
    dwb = args.dw_bits if args.dw_bits > 0 else wb
    tag = f"w{wb}_a{ab}_fl{args.first_last_bits}_dw{dwb}_qat{args.qat_epochs}"

    run = None
    if args.wandb:
        import wandb
        cfg = vars(args) | {"dw_bits_effective": dwb}
        run = wandb.init(project=args.wandb_project, name=tag, config=cfg, job_type="compress")

    check_packing_roundtrip(device)

    # ---- load the fp32 baseline -------------------------------------------------------------
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    targs = ckpt.get("args", {})
    model = mobilenet_v2_cifar(width_mult=targs.get("width_mult", 1.0),
                               dropout=targs.get("dropout", 0.2)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    train_loader, test_loader = get_loaders(args.data_dir, args.batch_size, args.workers, seed=args.seed)
    calib_loader = get_calib_loader(args.data_dir, args.batch_size, args.workers, seed=args.seed)

    t0 = time.time()
    fp32_acc, _ = evaluate(model, test_loader, device)
    base = fp32_baseline_bytes(model)

    folded = fold_bn(model)
    folded_acc, _ = evaluate(folded, test_loader, device)       # sanity check: should equal fp32_acc

    # ---- quantize -----------------------------------------------------------------------------
    qmodel, plan = quantize_model(folded, w_bits=wb, a_bits=ab, first_last_bits=args.first_last_bits,
                                  dw_bits=dwb, per_channel=bool(args.per_channel),
                                  w_clip=args.w_clip, act_percentile=args.act_percentile)
    qmodel.to(device)
    calibrate(qmodel, calib_loader, device, args.calib_batches)
    ptq_acc, _ = evaluate(qmodel, test_loader, device)
    print(f"[{tag}] fp32 {fp32_acc:.2f} | BN-folded {folded_acc:.2f} | PTQ {ptq_acc:.2f}")

    if args.qat_epochs > 0:
        qat_finetune(qmodel, train_loader, device, epochs=args.qat_epochs, lr=args.qat_lr)
        calibrate(qmodel, calib_loader, device, args.calib_batches)   # refresh activation ranges
    quant_acc, _ = evaluate(qmodel, test_loader, device)

    # ---- pack and measure ---------------------------------------------------------------------
    packed = convert_to_packed(qmodel).to(device)
    packed_acc, _ = evaluate(packed, test_loader, device)       # accuracy of the stored model
    mem = memory_report(packed)
    act = activation_report(qmodel, device)

    w_quant_data = mem["weights_packed"] + mem["weights_fp32_unquantized"]
    results = {
        "tag": tag,
        "weight_bits": wb, "act_bits": ab, "first_last_bits": args.first_last_bits, "dw_bits": dwb,
        "qat_epochs": args.qat_epochs,
        "fp32_acc": fp32_acc, "bn_folded_acc": folded_acc, "ptq_acc": ptq_acc,
        "quant_acc": quant_acc, "packed_acc": packed_acc, "acc_drop": fp32_acc - packed_acc,
        # sizes (MB, 1 MB = 2^20 bytes)
        "fp32_model_mb": base["total"] / MB,
        "fp32_weights_mb": base["weights"] / MB,
        "compressed_model_mb": mem["total"] / MB,
        "compressed_weights_mb": w_quant_data / MB,
        "metadata_kb": mem["metadata_total"] / 1024,
        "weight_scales_kb": mem["weight_scales"] / 1024,
        "act_qparams_kb": mem["act_qparams"] / 1024,
        "bias_kb": mem["bias"] / 1024,
        # compression ratios
        "model_cr": base["total"] / mem["total"],
        "weight_cr": base["weights"] / w_quant_data,
        "weight_cr_with_scales": base["weights"] / (w_quant_data + mem["weight_scales"]),
        "act_cr": act["fp32_total_bytes"] / act["quant_total_bytes"],
        "act_cr_with_qparams": act["fp32_total_bytes"] / act["quant_total_bytes_with_qparams"],
        "act_fp32_kb_per_image": act["fp32_total_bytes"] / 1024,
        "act_quant_kb_per_image": act["quant_total_bytes"] / 1024,
        "act_peak_fp32_kb": act["fp32_peak_tensor_bytes"] / 1024,
        "act_peak_quant_kb": act["quant_peak_tensor_bytes"] / 1024,
        "n_act_tensors": act["n_tensors"],
        "memory_breakdown_bytes": mem,
        "time_s": time.time() - t0,
    }

    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in results.items() if k != "memory_breakdown_bytes"}, indent=1))
    print(f"\n==> {tag}: acc {packed_acc:.2f}% (fp32 {fp32_acc:.2f}%) | model {results['compressed_model_mb']:.3f} MB "
          f"(CR {results['model_cr']:.2f}x) | weights CR {results['weight_cr']:.2f}x | act CR {results['act_cr']:.2f}x")

    with open(os.path.join(args.out_dir, f"{tag}.json"), "w") as f:
        json.dump(results | {"layer_plan": plan}, f, indent=1)
    with open(os.path.join(args.out_dir, "layer_plan.json"), "w") as f:
        json.dump(plan, f, indent=1)
    if args.save_model:
        torch.save(packed.state_dict(), os.path.join(args.out_dir, f"{tag}_packed.pt"))

    if run:
        run.log({k: v for k, v in results.items() if isinstance(v, (int, float))})
        run.finish()


if __name__ == "__main__":
    main()
