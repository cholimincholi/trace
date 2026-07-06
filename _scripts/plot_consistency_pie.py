#!/usr/bin/env python3
"""Pie: timeline-consistency x correctness, SFT(GRA) vs GRPO(TCRR), on TREA.
Buckets (MECE): consistent=T&R.
  consistent  -> answer O   (aligned, good)
  inconsistent-> answer X   (aligned, failure)
  inconsistent-> answer O   (others, robust/lucky)
  consistent  -> answer X   (others, tiny)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json

def load(p):
    d = json.load(open(p))
    return d["samples"] if isinstance(d, dict) and "samples" in d else d

def buckets(s):
    cons = [x for x in s if x["T"] and x["R"]]
    inc  = [x for x in s if not (x["T"] and x["R"])]
    co = sum(x["E"] for x in cons); cx = len(cons) - co
    io = sum(x["E"] for x in inc);  ix = len(inc) - io
    return co, ix, io, cx  # consistent->O, incon->X, incon->O, consistent->X

labels = ["timeline consistent → answer ✓",
          "timeline inconsistent → answer ✗",
          "timeline inconsistent → answer ✓",
          "timeline consistent → answer ✗"]
colors = ["#2ca02c", "#d62728", "#ff7f0e", "#c7c7c7"]
explode = [0.04, 0.04, 0, 0]

models = [("SFT (GRA)", "Eval/trea_2axis/sft_2axis.json"),
          ("GRPO (TCRR)", "Eval/trea_2axis/grpo_2axis.json")]

fig, axes = plt.subplots(1, 2, figsize=(13, 6))
for ax, (name, path) in zip(axes, models):
    vals = buckets(load(path)); n = sum(vals)
    wedges, _, autotexts = ax.pie(
        vals, explode=explode, colors=colors, startangle=90,
        autopct=lambda p: f"{p:.1f}%\n({int(round(p*n/100))})",
        pctdistance=0.72, textprops={"fontsize": 10})
    for t in autotexts:
        t.set_color("white"); t.set_fontweight("bold")
    autotexts[3].set_color("black")
    ax.set_title(f"{name}   (n={n})", fontsize=14, pad=12)
fig.legend(labels, loc="lower center", ncol=2, fontsize=11, frameon=False,
           bbox_to_anchor=(0.5, -0.04))
plt.tight_layout(rect=[0, 0.06, 1, 1])
plt.savefig("consistency_pie_2020.png", dpi=150, bbox_inches="tight")
print("saved consistency_pie_2020.png")
