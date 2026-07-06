"""Fair (TEC) dataset distribution figure: audio duration / TAG target *relative* position / TAR task.
Computed directly from the canonical Fair_TAG_100k + Fair_TAR_100k metadata."""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from collections import Counter

ROOT = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS"
tag = [x for x in json.load(open(f"{ROOT}/Fair_TAG_100k/metadata/train_metadata.json")) if x.get("success")]
tar = [x for x in json.load(open(f"{ROOT}/Fair_TAR_100k/metadata/train_metadata.json"))["annotation"] if x.get("success")]

# ---------- 1. Audio duration (TAG + TAR combined) ----------
durs = np.array([x["total_duration"] for x in tag] + [x["total_duration"] for x in tar])
dur_bins = [0, 15, 20, 25, 30, 40, 60.01]
dur_labels = ["10-15", "15-20", "20-25", "25-30", "30-40", "40-60"]
dur_pct = 100 * np.histogram(durs, bins=dur_bins)[0] / len(durs)

# ---------- 2. TAG target relative midpoint (midpoint / total_duration) ----------
rel = []
for x in tag:
    sp = x.get("target_spans")
    s, e = (sp[0][0], sp[0][1]) if sp else (x["answer_start"], x["answer_end"])
    rel.append(((s + e) / 2) / x["total_duration"])
rel = np.array(rel)
rel_edges = np.linspace(0, 1, 6)
rel_labels = ["0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]
rel_pct = 100 * np.histogram(rel, bins=rel_edges)[0] / len(rel)

# ---------- 3. TAR task ----------
name_map = {"ordering": "Ordering", "nth": "Position", "duration": "Duration",
            "counting": "Counting", "presence": "Presence"}
order = ["ordering", "nth", "duration", "counting", "presence"]
c = Counter(x["subtask"] for x in tar)
tar_pct = [100 * c[k] / len(tar) for k in order]
tar_names = [name_map[k] for k in order]

# ---------- style ----------
BAR = "#9ec9e8"          # light blue bars (matches reference)
EDGE = "#5b8fbf"
PIE = ["#3b6fb5", "#4cae9e", "#e8c33f", "#e1574c", "#9b6fb0"]  # blue/teal/gold/red/purple
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

fig = plt.figure(figsize=(11, 7))
gs = GridSpec(2, 2, height_ratios=[1, 1], hspace=0.45, wspace=0.05)

# top: duration (full width)
ax1 = fig.add_subplot(gs[0, :])
b = ax1.bar(dur_labels, dur_pct, color=BAR, edgecolor=EDGE, linewidth=0.8)
ax1.set_title("Audio Duration Distribution", fontweight="bold")
ax1.set_xlabel("Duration bin (s)"); ax1.set_ylabel("Examples (%)")
ax1.set_ylim(0, max(dur_pct) * 1.18)
for r, v in zip(b, dur_pct):
    ax1.text(r.get_x() + r.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", fontsize=9)

# bottom-left: TAG relative target position
ax2 = fig.add_subplot(gs[1, 0])
b2 = ax2.bar(rel_labels, rel_pct, color=BAR, edgecolor=EDGE, linewidth=0.8)
ax2.set_title("TAG Target Relative Position", fontweight="bold")
ax2.set_xlabel("Relative midpoint (midpoint / duration)"); ax2.set_ylabel("TAG examples (%)")
ax2.set_ylim(0, max(rel_pct) * 1.18)
ax2.tick_params(axis="x", labelsize=9)
for r, v in zip(b2, rel_pct):
    ax2.text(r.get_x() + r.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", fontsize=9)

# bottom-right: TAR task pie
ax3 = fig.add_subplot(gs[1, 1])
ax3.pie(tar_pct, colors=PIE, autopct="%.1f%%", startangle=90,
        counterclock=False, wedgeprops=dict(edgecolor="white", linewidth=1.2),
        textprops=dict(fontsize=9, color="black", fontweight="bold"), pctdistance=0.72)
ax3.set_title("TAR Task Distribution", fontweight="bold")
ax3.legend(tar_names, loc="center left", bbox_to_anchor=(0.95, 0.5),
           frameon=False, fontsize=9)

fig.savefig("/home1/irteam/Qwen2Audio-GRPO/fair_dataset_stats.png", dpi=200, bbox_inches="tight")
print("saved fair_dataset_stats.png")
print("DUR%:", dict(zip(dur_labels, dur_pct.round(1))))
print("REL%:", dict(zip(rel_labels, rel_pct.round(1))), "| mean rel =", round(rel.mean(), 3))
print("TAR%:", dict(zip(tar_names, [round(p, 1) for p in tar_pct])))
print("N: TAG=%d  TAR=%d  combined-audio=%d" % (len(tag), len(tar), len(durs)))
