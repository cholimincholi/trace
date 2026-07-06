"""Fair TAG bias-control figure (50k nested): (1) mode balance, (2) target absolute midpoint spread.
Shows what we actually controlled: balanced modes + no early-position shortcut."""
import json, re
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

d = json.load(open("/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Fair_nested/tag_50k.json"))["annotation"]

def spans(x):
    return [(float(a), float(b)) for a, b in re.findall(r"([\d.]+) to ([\d.]+)", x["text"])]

# ---- 1. mode balance ----
order = ["single", "long", "repeat", "repeat_long"]
labels_m = ["Single", "Long", "Repeat", "Repeat-long"]
c = Counter(x.get("mode") for x in d)
mode_pct = [100 * c[k] / len(d) for k in order]

# ---- 2. target RELATIVE midpoint (first span / total_duration), all modes ----
rel = np.array([((spans(x)[0][0] + spans(x)[0][1]) / 2) / x["total_duration"]
                for x in d if spans(x)])
edges = np.linspace(0, 1, 11)
labels_p = ["0-.1", ".1-.2", ".2-.3", ".3-.4", ".4-.5", ".5-.6", ".6-.7", ".7-.8", ".8-.9", ".9-1"]
pos_pct = 100 * np.histogram(rel, bins=edges)[0] / len(rel)

# ---- style ----
BAR, EDGE = "#9ec9e8", "#5b8fbf"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1, 1.4], "wspace": 0.25})

# left: mode balance
b1 = ax1.bar(labels_m, mode_pct, color=BAR, edgecolor=EDGE, linewidth=0.8)
ax1.axhline(25, ls="--", lw=1, color="#888", zorder=0)
ax1.text(3.45, 25.6, "25%", color="#888", fontsize=9, ha="right")
ax1.set_title("TAG Mode Balance", fontweight="bold")
ax1.set_ylabel("Examples (%)"); ax1.set_ylim(0, 32)
ax1.tick_params(axis="x", labelsize=9.5)
for r, v in zip(b1, mode_pct):
    ax1.text(r.get_x() + r.get_width()/2, v + 0.5, f"{v:.1f}", ha="center", fontsize=9)

# right: absolute midpoint spread
b2 = ax2.bar(labels_p, pos_pct, color=BAR, edgecolor=EDGE, linewidth=0.8)
ax2.set_title("TAG Target Relative Position", fontweight="bold")
ax2.set_xlabel("Relative midpoint (midpoint / duration)"); ax2.set_ylabel("TAG examples (%)")
ax2.set_ylim(0, max(pos_pct) * 1.18)
ax2.tick_params(axis="x", labelsize=8.5)
for r, v in zip(b2, pos_pct):
    ax2.text(r.get_x() + r.get_width()/2, v + 0.3, f"{v:.1f}", ha="center", fontsize=8.5)

fig.savefig("/home1/irteam/Qwen2Audio-GRPO/fair_position_control.png", dpi=200, bbox_inches="tight")
print("saved fair_position_control.png")
print("MODE%:", dict(zip(labels_m, [round(p,1) for p in mode_pct])))
print("REL%:", dict(zip(labels_p, pos_pct.round(1))), "| mean rel = %.3f" % rel.mean(), "| n=%d" % len(d))
