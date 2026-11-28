"""Q1(c): plot loss / accuracy curves from checkpoints/history.json -> results/curves.png"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

hist_path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/history.json"
out = sys.argv[2] if len(sys.argv) > 2 else "results/curves.png"
os.makedirs(os.path.dirname(out), exist_ok=True)
h = json.load(open(hist_path))

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(h["epoch"], h["train_loss"], label="train")
ax[0].plot(h["epoch"], h["test_loss"], label="test")
ax[0].set_title("Cross-entropy loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
ax[1].plot(h["epoch"], h["train_acc"], label="train")
ax[1].plot(h["epoch"], h["test_acc"], label="test")
ax[1].set_title("Top-1 accuracy (%)"); ax[1].set_xlabel("epoch"); ax[1].legend()
ax[2].plot(h["epoch"], h["lr"])
ax[2].set_title("Learning rate (one-cycle)"); ax[2].set_xlabel("epoch")
for a in ax:
    a.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(out, dpi=150)
print(f"saved {out} | final test acc {h['test_acc'][-1]:.2f}% | best {max(h['test_acc']):.2f}%")
