"""Collect results/*.json into results/summary.csv + summary.md, and draw a local parallel
coordinates plot (results/parallel_coords.png) as a backup for the W&B chart."""
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLS = ["weight_bits", "act_bits", "dw_bits", "first_last_bits", "qat_epochs", "ptq_acc", "packed_acc",
        "acc_drop", "compressed_model_mb", "model_cr", "weight_cr", "weight_cr_with_scales", "act_cr",
        "metadata_kb"]

rows = []
for f in sorted(glob.glob("results/w*_a*.json")):
    r = json.load(open(f))
    rows.append({c: r[c] for c in COLS})
if not rows:
    raise SystemExit("no results/*.json found - run test.py first")
rows.sort(key=lambda r: (-r["weight_bits"], -r["act_bits"], -r["dw_bits"]))

with open("results/summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=COLS)
    w.writeheader()
    w.writerows(rows)


def fmt(v):
    return f"{v:.2f}" if isinstance(v, float) else str(v)


with open("results/summary.md", "w") as f:
    f.write("| " + " | ".join(COLS) + " |\n|" + "---|" * len(COLS) + "\n")
    for r in rows:
        f.write("| " + " | ".join(fmt(r[c]) for c in COLS) + " |\n")
print(open("results/summary.md").read())

# local parallel-coordinates plot
axes = ["weight_bits", "act_bits", "dw_bits", "model_cr", "act_cr", "packed_acc"]
lo = {a: min(r[a] for r in rows) for a in axes}
hi = {a: max(r[a] for r in rows) for a in axes}
cmap = plt.get_cmap("viridis")
accs = [r["packed_acc"] for r in rows]
amin, amax = min(accs), max(accs)
fig, ax = plt.subplots(figsize=(11, 5))
for r in rows:
    ys = [(r[a] - lo[a]) / (hi[a] - lo[a] + 1e-9) for a in axes]
    ax.plot(range(len(axes)), ys, color=cmap((r["packed_acc"] - amin) / (amax - amin + 1e-9)), lw=2, alpha=0.85)
for i, a in enumerate(axes):
    ax.axvline(i, color="k", lw=0.8)
    ax.text(i, -0.08, f"{lo[a]:.3g}", ha="center", va="top", fontsize=8)
    ax.text(i, 1.04, f"{hi[a]:.3g}", ha="center", va="bottom", fontsize=8)
ax.set_xticks(range(len(axes)))
ax.set_xticklabels(axes)
ax.tick_params(axis="x", pad=18)
ax.set_yticks([])
ax.set_title("Compression sweep (colour = test accuracy)")
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(amin, amax))
fig.colorbar(sm, ax=ax, label="packed_acc (%)")
plt.tight_layout()
plt.savefig("results/parallel_coords.png", dpi=150)
print("saved results/summary.csv, results/summary.md, results/parallel_coords.png")
