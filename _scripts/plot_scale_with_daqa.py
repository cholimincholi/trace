#!/usr/bin/env python3
"""Scale-sensitivity figure, now 5 panels (adds DAQA). All values measured."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

x = [20, 40, 60, 100]  # TEC data (K): 10:10/20:20/30:30/50:50
panels = [
    ("Clotho-Moment (mIoU)", [53.04, 61.15, 65.76, 66.55], "#1f77b4"),
    ("UnAV-100 (mIoU)",      [59.46, 60.11, 59.94, 57.45], "#1f77b4"),
    ("TREA (Acc)",           [77.50, 78.00, 76.83, 76.00], "#ff7f0e"),
    ("TSQA (Acc)",           [35.91, 37.88, 37.73, 33.79], "#ff7f0e"),
    ("DAQA (Acc)",           [48.34, 48.25, 48.16, 35.00], "#ff7f0e"),
]
fig, axes = plt.subplots(1, 5, figsize=(20, 3.2))
for ax, (title, y, c) in zip(axes, panels):
    ax.plot(x, y, "-o", color=c, markersize=7, linewidth=2)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("TEC data (K)", fontsize=11)
    ax.set_xticks(x)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
axes[0].set_ylabel("Score", fontsize=11)
plt.tight_layout()
plt.savefig("scale_sensitivity_2020.png", dpi=150, bbox_inches="tight")
print("saved scale_sensitivity_2020.png")
