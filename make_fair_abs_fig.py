"""TAG target ABSOLUTE midpoint distribution (50k nested) — the axis stratify_target actually controls."""
import json, re
import numpy as np
import matplotlib.pyplot as plt

d = json.load(open("/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Fair_nested/tag_50k.json"))["annotation"]

def spans(x):
    return [(float(a), float(b)) for a, b in re.findall(r"([\d.]+) to ([\d.]+)", x["text"])]

bins = [0, 5, 10, 15, 20, 25, 30, 40, 60.01]
labels = ["0-5", "5-10", "10-15", "15-20", "20-25", "25-30", "30-40", "40-60"]

def absmid(items):
    return np.array([(spans(x)[0][0] + spans(x)[0][1]) / 2 for x in items if spans(x)])

allm = absmid(d)
all_pct = 100 * np.histogram(allm, bins=bins)[0] / len(allm)

# by-mode (shows single/long spread vs repeat early-by-construction)
modes = [("single", "Single"), ("long", "Long"), ("repeat", "Repeat"), ("repeat_long", "Repeat-long")]
mode_pct = {}
for k, _ in modes:
    m = absmid([x for x in d if x.get("mode") == k])
    mode_pct[k] = 100 * np.histogram(m, bins=bins)[0] / len(m)

BAR, EDGE = "#9ec9e8", "#5b8fbf"
MCOL = {"single": "#3b6fb5", "long": "#4cae9e", "repeat": "#e1574c", "repeat_long": "#9b6fb0"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"wspace": 0.22})

# left: all modes
b = ax1.bar(labels, all_pct, color=BAR, edgecolor=EDGE, linewidth=0.8)
ax1.set_title("TAG Target Absolute Position (all modes)", fontweight="bold")
ax1.set_xlabel("Midpoint bin (s)"); ax1.set_ylabel("TAG examples (%)")
ax1.set_ylim(0, max(all_pct) * 1.18); ax1.tick_params(axis="x", labelsize=9)
for r, v in zip(b, all_pct):
    ax1.text(r.get_x() + r.get_width()/2, v + 0.3, f"{v:.1f}", ha="center", fontsize=8.5)

# right: by mode (grouped line/bars)
x = np.arange(len(labels)); w = 0.2
for i, (k, lab) in enumerate(modes):
    ax2.bar(x + (i - 1.5) * w, mode_pct[k], w, label=lab, color=MCOL[k], edgecolor="white", linewidth=0.4)
ax2.set_title("By mode", fontweight="bold")
ax2.set_xlabel("Midpoint bin (s)"); ax2.set_ylabel("% within mode")
ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=9)
ax2.legend(frameon=False, fontsize=9)

fig.savefig("/home1/irteam/Qwen2Audio-GRPO/fair_abs_position.png", dpi=200, bbox_inches="tight")
print("saved fair_abs_position.png")
print("ALL%:", dict(zip(labels, all_pct.round(1))), "| mean = %.1fs" % allm.mean())
for k, lab in modes:
    print(f"{lab:12s} mean=%.1fs %s" % (absmid([x for x in d if x.get('mode')==k]).mean(), mode_pct[k].round(1)))
