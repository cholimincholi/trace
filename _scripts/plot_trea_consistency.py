#!/usr/bin/env python3
"""TREA timeline consistency (GRA vs TCRR), 2 panels, no accuracy.
(a) timeline-audio (T-A) inconsistency; (b) timeline-answer (T-R) inconsistency.
Each panel: overall + per-subtask. Unified colors, single legend, one-decimal labels."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

groups=["Overall","Order","Count","Duration"]
TA={"GRA":[63.6,57.3,70.1,63.3], "TCRR":[58.5,53.7,62.5,59.2]}
TR={"GRA":[35.3,32.3,30.5,43.1], "TCRR":[20.6,11.0,16.5,34.3]}
GRA_C="#bdbdbd"; TCRR_C="#1f77b4"

fig, axes = plt.subplots(1,2, figsize=(11,4.2))
def bars(ax,gra,tcrr,title,tag):
    x=np.arange(len(groups)); w=0.36
    ax.bar(x-w/2,gra,w,color=GRA_C,edgecolor="#555",linewidth=0.5,label="GRA (SFT)")
    ax.bar(x+w/2,tcrr,w,color=TCRR_C,edgecolor="#555",linewidth=0.5,label="TCRR (GRPO)")
    for off,vv in [(-w/2,gra),(w/2,tcrr)]:
        for xi,v in enumerate(vv): ax.text(xi+off,v+0.8,f"{v:.1f}",ha='center',fontsize=8.5,color='#333')
    ax.axvline(0.5,color='#ddd',lw=1,ls='--')   # separate overall from subtasks
    ax.set_xticks(x); ax.set_xticklabels(groups,fontsize=10.5); ax.set_ylim(0,75)
    ax.set_ylabel("Inconsistency (%) ↓".replace("\\",""),fontsize=12); ax.set_title(title,fontsize=12.5)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.text(-0.13,1.03,tag,transform=ax.transAxes,fontsize=15,fontweight='bold')
bars(axes[0],TA["GRA"],TA["TCRR"],"Timeline audio inconsistency","(a)")
bars(axes[1],TR["GRA"],TR["TCRR"],"Timeline answer inconsistency","(b)")
h,l=axes[0].get_legend_handles_labels()
fig.legend(h,l,loc="lower center",ncol=2,fontsize=11,frameon=False,bbox_to_anchor=(0.5,-0.03))
plt.tight_layout(rect=[0,0.04,1,1])
plt.savefig("figures/trea_consistency.png",dpi=200,bbox_inches="tight")
print("saved")
