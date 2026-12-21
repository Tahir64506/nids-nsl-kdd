"""Draws the seen vs unseen figure from the CSV that seen.py writes.

Run from anywhere (after seen.py):
    python scripts/seenfig.py

Reads  outputs/MLP_seen_unseen_by_attack_type.csv
Writes images/seen_unseen.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
t = pd.read_csv(ROOT / "outputs" / "MLP_seen_unseen_by_attack_type.csv").rename(columns={
    "class": "cls", "attack_type": "label", "test_records": "n", "unseen_in_training": "unseen",
    "detected_share": "detected", "train_records": "train_n"})
t = t[t.n >= 100].copy()
t = t.sort_values(["unseen", "cls", "n"], ascending=[True, True, False]).reset_index(drop=True)

NAVY, GOLD = "#264653", "#E9C46A"
fig, ax = plt.subplots(figsize=(9, 5.6), dpi=200)
y = range(len(t))[::-1]
for yi, (_, r) in zip(y, t.iterrows()):
    ax.barh(yi, r.detected * 100, color=GOLD if r.unseen else NAVY, height=0.7)
    ax.text(r.detected * 100 + 1.2, yi,
            f"{r.detected * 100:.1f}%   (test {int(r.n):,}, train {int(r.train_n):,})",
            va="center", fontsize=7.6, color="#333333")
ax.set_yticks(list(y))
ax.set_yticklabels([f"{l}  [{c}]" for l, c in zip(t.label, t.cls)], fontsize=8)
ax.set_xlim(0, 128)
ax.set_xticks([0, 20, 40, 60, 80, 100])
ax.set_xlabel("share of records flagged as an attack (%)", fontsize=9)
ax.set_title("MLP detection by attack type on KDDTest+ (types with 100 or more test records)", fontsize=10)
ax.legend(handles=[Patch(color=NAVY, label="type seen in training"),
                   Patch(color=GOLD, label="type never seen in training")],
          loc="lower right", fontsize=8, frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="x", color="#DDDDDD", lw=0.6)
ax.set_axisbelow(True)
plt.tight_layout()
(ROOT / "images").mkdir(exist_ok=True)
plt.savefig(ROOT / "images" / "seen_unseen.png", facecolor="white")
print("Saved", ROOT / "images" / "seen_unseen.png")
