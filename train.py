"""
Q1: Train the fp32 MobileNet-v2 baseline on CIFAR-10.

Example:
    python train.py --epochs 100 --batch_size 128 --lr 0.1 --wandb
Resume after a disconnect (continues the same LR schedule):
    python train.py --epochs 100 --resume checkpoints/last.pt --resume_log results_train_log.txt --wandb
"""
import argparse
import json
import os
import re
import time

import torch
import torch.nn as nn

from src.data import get_loaders
from src.model import mobilenet_v2_cifar
from src.utils import evaluate, get_device, set_seed

HIST_KEYS = ["epoch", "train_loss", "train_acc", "test_loss", "test_acc", "lr"]
LOG_RE = re.compile(r"ep\s+(\d+)/\d+ \| train loss ([\d.]+) acc\s+([\d.]+) \| test loss ([\d.]+) "
                    r"acc\s+([\d.]+) \| lr ([\d.]+)")


def parse_args():
    p = argparse.ArgumentParser(description="Train MobileNet-v2 on CIFAR-10")
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--out_dir", default="./checkpoints")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--width_mult", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--no_cutout", action="store_true")
    p.add_argument("--no_amp", action="store_true", help="disable mixed-precision training")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", default="", help="checkpoint to resume from (e.g. checkpoints/last.pt)")
    p.add_argument("--resume_log", default="",
                   help="old console log used to rebuild the curve history if history.json is missing")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_project", default="mbv2-cifar10-compression")
    return p.parse_args()


def param_groups(model, weight_decay):
    """No weight decay on BN parameters and biases (standard practice)."""
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


def history_from_log(path, upto_epoch):
    """Rebuild the per-epoch history from a saved console log (tee output)."""
    hist = {k: [] for k in HIST_KEYS}
    seen = {}
    with open(path) as f:
        for line in f:
            m = LOG_RE.search(line)
            if m:
                vals = [int(m.group(1))] + [float(m.group(i)) for i in range(2, 7)]
                seen[vals[0]] = vals                    # keep the last occurrence of each epoch
    for ep in sorted(seen):
        if ep <= upto_epoch:
            for k, v in zip(HIST_KEYS, seen[ep]):
                hist[k].append(v)
    return hist


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    os.makedirs(args.out_dir, exist_ok=True)
    hist_path = os.path.join(args.out_dir, "history.json")

    train_loader, test_loader = get_loaders(args.data_dir, args.batch_size, args.workers,
                                            cutout=not args.no_cutout, seed=args.seed)
    model = mobilenet_v2_cifar(width_mult=args.width_mult, dropout=args.dropout).to(device)
    model = model.to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"MobileNet-v2 (width {args.width_mult}) params: {n_params:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.SGD(param_groups(model, args.weight_decay), lr=args.lr,
                                momentum=args.momentum, nesterov=True)
    steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=steps, pct_start=0.15,
        anneal_strategy="cos", div_factor=25, final_div_factor=1e3)
    use_amp = (not args.no_amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = {k: [] for k in HIST_KEYS}
    start_epoch, best_acc = 1, 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        start_epoch = ckpt["epoch"] + 1
        if "optimizer" in ckpt:                         # full resume
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            scaler.load_state_dict(ckpt["scaler"])
        else:                                           # old checkpoint: fast-forward the LR schedule
            for _ in range(ckpt["epoch"] * len(train_loader)):
                scheduler.step()
        if os.path.exists(hist_path):
            history = json.load(open(hist_path))
        elif args.resume_log and os.path.exists(args.resume_log):
            history = history_from_log(args.resume_log, ckpt["epoch"])
        history = {k: v[: ckpt["epoch"]] for k, v in history.items()}
        best_acc = max(history["test_acc"]) if history["test_acc"] else ckpt.get("test_acc", 0.0)
        print(f"Resumed from epoch {ckpt['epoch']} (test acc {ckpt.get('test_acc', 0):.2f}%), "
              f"lr now {optimizer.param_groups[0]['lr']:.4f}, history has {len(history['epoch'])} epochs")

    run = None
    if args.wandb:
        import wandb
        run = wandb.init(project=args.wandb_project,
                         name="baseline-fp32" + ("-resumed" if args.resume else ""),
                         config=vars(args), job_type="train")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(x)
                loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)

        train_loss, train_acc = loss_sum / total, 100.0 * correct / total
        test_acc, test_loss = evaluate(model, test_loader, device)
        lr = optimizer.param_groups[0]["lr"]
        for k, v in zip(HIST_KEYS, [epoch, train_loss, train_acc, test_loss, test_acc, lr]):
            history[k].append(v)
        print(f"ep {epoch:3d}/{args.epochs} | train loss {train_loss:.4f} acc {train_acc:6.2f} | "
              f"test loss {test_loss:.4f} acc {test_acc:6.2f} | lr {lr:.4f} | {time.time() - t0:.0f}s",
              flush=True)
        if run:
            run.log({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                     "test_loss": test_loss, "test_acc": test_acc, "lr": lr})

        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                 "args": vars(args), "epoch": epoch, "test_acc": test_acc}
        torch.save(state, os.path.join(args.out_dir, "last.pt"))
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(state, os.path.join(args.out_dir, "best.pt"))
        with open(hist_path, "w") as f:                 # saved every epoch -> survives disconnects
            json.dump(history, f, indent=1)

    print(f"Best test top-1: {best_acc:.2f}%   final: {history['test_acc'][-1]:.2f}%")
    if run:
        run.summary["best_test_acc"] = best_acc
        run.summary["final_test_acc"] = history["test_acc"][-1]
        run.finish()


if __name__ == "__main__":
    main()
