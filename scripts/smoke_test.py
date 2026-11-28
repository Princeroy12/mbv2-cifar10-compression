"""
Quick self-check (< 1 min, no dataset needed). Run this first on Colab:
    python scripts/smoke_test.py
Checks: model shape, BN folding is exact, pack/unpack is lossless, packed model == fake-quant
model, and the size accounting runs.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from src.model import mobilenet_v2_cifar  # noqa: E402
from src.quant import (activation_report, calibrate, check_packing_roundtrip,  # noqa: E402
                       convert_to_packed, fold_bn, fp32_baseline_bytes, memory_report, quantize_model)

torch.manual_seed(0)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = mobilenet_v2_cifar().to(dev)

# give BN non-trivial statistics so the folding check means something
model.train()
with torch.no_grad():
    for _ in range(3):
        model(torch.randn(16, 3, 32, 32, device=dev))
model.eval()

x = torch.randn(8, 3, 32, 32, device=dev)
print("params:", sum(p.numel() for p in model.parameters()))
assert model(x).shape == (8, 10)

folded = fold_bn(model)
ref = model(x)
err = ((folded(x) - ref).abs().max() / ref.abs().max().clamp_min(1e-12)).item()
print(f"BN folding max relative error: {err:.2e}")
assert err < 1e-3, "BN folding is wrong"

assert check_packing_roundtrip(dev)
print("pack/unpack round trip: OK")

fake_loader = [(torch.randn(16, 3, 32, 32), torch.zeros(16, dtype=torch.long)) for _ in range(3)]
for wb, ab in [(8, 8), (4, 8), (4, 4), (3, 6)]:
    q, plan = quantize_model(folded, w_bits=wb, a_bits=ab, first_last_bits=8)
    q.to(dev)
    calibrate(q, fake_loader, dev, n_batches=3)
    p = convert_to_packed(q).to(dev)
    with torch.no_grad():
        qo = q(x)
        d = ((p(x) - qo).abs().max() / qo.abs().max().clamp_min(1e-12)).item()
    mem = memory_report(p)
    act = activation_report(q, dev)
    base = fp32_baseline_bytes(model)
    print(f"w{wb}a{ab}: packed-vs-fakequant diff {d:.2e} | model {mem['total'] / 2**20:.3f} MB "
          f"(CR {base['total'] / mem['total']:.2f}x) | metadata {mem['metadata_total'] / 1024:.1f} KB | "
          f"act CR {act['fp32_total_bytes'] / act['quant_total_bytes']:.2f}x ({act['n_tensors']} tensors)")
    assert d < 1e-3, "packed model differs from fake-quant model"
print(f"{len(plan)} quantized layers; kinds: {sorted(set(r['kind'] for r in plan))}")
print("ALL SMOKE TESTS PASSED")
