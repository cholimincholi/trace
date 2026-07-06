#!/usr/bin/env python3
"""(a) SFT vs GRPO consistency×correctness pies (before/after)
   (b) per-subtask inconsistency reduction (audio T & answer R), SFT->GRPO."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, json, collections

def load(p):
    d=json.load(open(p)); return d['samples'] if isinstance(d,dict) and 'samples' in d else d
SFT=load("Eval/trea_2axis/sft_2axis.json"); GRPO=load("Eval/trea_2axis/grpo_2axis.json")

def buckets(s):  # con->O, con->X, inc->O, inc->X
    co=sum(1 for x in s if x['T'] and x['R'] and x['E'])
    cx=sum(1 for x in s if x['T'] and x['R'] and not x['E'])
    io=sum(1 for x in s if not(x['T'] and x['R']) and x['E'])
    ix=sum(1 for x in s if not(x['T'] and x['R']) and not x['E'])
    return [co,ix,io,cx]
labels=["timeline consistent → ✓","timeline inconsistent → ✗",
        "timeline inconsistent → ✓","timeline consistent → ✗"]
colors=["#2ca02c","#d62728","#ff7f0e","#c7c7c7"]; explode=[0.04,0.04,0,0]

fig=plt.figure(figsize=(15,5))
gs=fig.add_gridspec(1,3,width_ratios=[1,1,1.25],wspace=0.25)
# --- (a) two pies ---
for k,(name,s) in enumerate([("SFT (GRA)",SFT),("GRPO (TCRR)",GRPO)]):
    ax=fig.add_subplot(gs[0,k]); v=buckets(s); n=sum(v)
    w,_,at=ax.pie(v,explode=explode,colors=colors,startangle=90,
                  autopct=lambda p:f"{p:.0f}%",pctdistance=0.7,textprops={"fontsize":11})
    for t in at: t.set_color("white"); t.set_fontweight("bold")
    at[3].set_color("black")
    ax.set_title(f"{name}  (n={n})",fontsize=13,pad=8)
    if k==0: ax.text(-0.15,1.02,"(a)",transform=ax.transAxes,fontsize=16,fontweight='bold')

# --- (b) per-subtask inconsistency reduction ---
def by_sub(s):
    d=collections.defaultdict(list)
    for x in s: d[x['subtask']].append(x)
    return {k:dict(T=sum(1 for z in v if not z['T'])/len(v)*100,
                   R=sum(1 for z in v if not z['R'])/len(v)*100) for k,v in d.items()}
bs,bg=by_sub(SFT),by_sub(GRPO)
subs=["order","count","duration"]
axb=fig.add_subplot(gs[0,2])
x=np.arange(len(subs)); w=0.18
# audio (T): SFT/GRPO ; answer (R): SFT/GRPO
audS=[bs[s]['T'] for s in subs]; audG=[bg[s]['T'] for s in subs]
ansS=[bs[s]['R'] for s in subs]; ansG=[bg[s]['R'] for s in subs]
axb.bar(x-1.5*w,audS,w,color="#f4a6a6",label="audio incon — SFT")
axb.bar(x-0.5*w,audG,w,color="#d62728",label="audio incon — GRPO")
axb.bar(x+0.5*w,ansS,w,color="#ffd0a0",label="answer incon — SFT")
axb.bar(x+1.5*w,ansG,w,color="#ff7f0e",label="answer incon — GRPO")
for xi,(a,b_) in enumerate(zip(audS,audG)):
    axb.annotate("",xy=(xi-0.5*w,b_),xytext=(xi-1.5*w,a),
                 arrowprops=dict(arrowstyle="->",color="#7a0000",lw=1.3))
for xi,(a,b_) in enumerate(zip(ansS,ansG)):
    axb.annotate("",xy=(xi+1.5*w,b_),xytext=(xi+0.5*w,a),
                 arrowprops=dict(arrowstyle="->",color="#a65000",lw=1.3))
axb.set_xticks(x); axb.set_xticklabels(subs,fontsize=12)
axb.set_ylabel("inconsistency (%)",fontsize=12); axb.set_ylim(0,65)
axb.set_title("Per-subtask inconsistency ↓ (SFT→GRPO)",fontsize=13)
axb.legend(fontsize=8.5,loc="upper center",bbox_to_anchor=(0.5,-0.10),ncol=2,frameon=False)
axb.spines['top'].set_visible(False); axb.spines['right'].set_visible(False)
axb.text(-0.18,1.02,"(b)",transform=axb.transAxes,fontsize=16,fontweight='bold')

# shared legend for pies
fig.legend(labels,loc="lower left",ncol=2,fontsize=9.5,frameon=False,bbox_to_anchor=(0.06,-0.04))
plt.savefig("figures/pie_plus_subtask.png",dpi=150,bbox_inches="tight")
print("saved figures/pie_plus_subtask.png")
