"""Chart: earlier version vs current system on the hand-written challenge set -> results/challenge_before_after.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import RESULTS_DIR

d = pd.read_csv(RESULTS_DIR / "challenge_summary.csv").set_index("tag")
cols = [("v2_deployed", "Earlier version", "#9aa5b4"), ("deployed", "Current system", "#2a78d6")]
cols = [c for c in cols if c[0] in d.index]
metrics = [("accuracy", "Overall accuracy"), ("scams_caught", "Scams caught"), ("genuine_passed", "Genuine not flagged")]
fig, ax = plt.subplots(figsize=(9, 4.2), dpi=160)
w = 0.36
for i, (tag, label, color) in enumerate(cols):
    xs = [j + (i - 0.5) * w for j in range(len(metrics))]
    vals = [d.loc[tag, m] for m, _ in metrics]
    ax.bar(xs, vals, w * 0.92, color=color, label=label)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.01, f"{v:.1%}", ha="center", va="bottom", fontsize=10, color="#14213d")
ax.set_xticks(range(len(metrics)), [m[1] for m in metrics], fontsize=11)
ax.set_ylim(0.5, 1.05)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#e4e3df")
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower right")
ax.set_title("Hand-written challenge set (101 messages)", loc="left", fontsize=12)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "challenge_before_after.png", facecolor="white")
print("saved")
