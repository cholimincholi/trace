#!/usr/bin/env python3
"""(a) stacked-bar consistency×correctness composition (SFT vs GRPO)
   (b) audio-inconsistency per subtask, (c) answer-inconsistency per subtask."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, json, collections

def load(p):
    d=json.load(open(p)); return d['samples'] if isinstance(d,dict) and 'samples' in d else d
SFT=load("Eval/trea_2axis/sft_2axis.json"); GRPO=load("Eval/trea_2axis/grpo_2axis.json")

def comp(s):  # con->O, con->X, inc->O, inc->X (as % of n)
    n=len(s)
    co=sum(1 for x in s if x['T'] and x['R'] and x['E'])/n*100
    cx=sum(1 for x in s if x['T'] and x['R'] and not x['E'])/n*100
    io=sum(1 for x in s if not(x['T'] and x['R']) and x['E'])/n*100
    ix=sum(1 for x in s if not(x['T'] and x['R']) and not x['E'])/n*100
    return [co,cx,io,ix]
seg_lab=["timeline consistent → ✓","timeline consistent → ✗",
         "timeline inconsistent → ✓","timeline inconsistent → ✗"]
seg_col=["#2ca02c","#c7c7c7","#ff7f0e","#d62728"]

def by_sub(s):
    d=collections.defaultdict(list)
    for x in s: d[x['subtask']].append(x)
    return {k:dict(T=sum(1 for z in v if not z['T'])/len(v)*100,
                   R=sum(1 for z in v if not z['R'])/len(v)*100) for k,v in d.items()}
bs,bg=by_sub(SFT),by_sub(GRPO); subs=["order","count","duration"]

fig=plt.figure(figsize=(15,5))
gs=fig.add_gridspec(1,3,width_ratios=[0.9,1,1],wspace=0.28)

# ---- (a) stacked bar ----
axa=fig.add_subplot(gs[0,0])
models=[("SFT (GRA)",comp(SFT)),("GRPO (TCRR)",comp(GRPO))]
x=[0,1]
for xi,(name,vals) in enumerate(models):
    bottom=0
    for k in range(4):
        axa.bar(xi,vals[k],bottom=bottom,color=seg_col[k],width=0.62,
                label=seg_lab[k] if xi==0 else None,edgecolor='white',linewidth=0.6)
        if vals[k]>3:
            axa.text(xi,bottom+vals[k]/2,f"{vals[k]:.0f}",ha='center',va='center',
                     color='white' if k!=1 else 'black',fontweight='bold',fontsize=10.5)
        bottom+=vals[k]
axa.set_xticks(x); axa.set_xticklabels([m[0] for m in models],fontsize=11)
axa.set_ylabel("share of TREA samples (%)",fontsize=12); axa.set_ylim(0,100)
axa.set_title("Consistency × correctness",fontsize=12.5)
axa.spines['top'].set_visible(False); axa.spines['right'].set_visible(False)
axa.text(-0.22,1.03,"(a)",transform=axa.transAxes,fontsize=16,fontweight='bold')

# ---- (b)/(c) per-subtask inconsistency mini-panels ----
def subpanel(ax, key, colS, colG, title, tag):
    xx=np.arange(len(subs)); w=0.34
    vS=[bs[s][key] for s in subs]; vG=[bg[s][key] for s in subs]
    ax.bar(xx-w/2,vS,w,color=colS,label="SFT")
    ax.bar(xx+w/2,vG,w,color=colG,label="GRPO")
    for xi,(a,b_) in enumerate(zip(vS,vG)):
        ax.annotate("",xy=(xi+w/2,b_),xytext=(xi-w/2,a),
                    arrowprops=dict(arrowstyle="->",color="#333",lw=1.4))
        ax.text(xi-w/2,a+1.2,f"{a:.0f}",ha='center',fontsize=9,color=colG)
        ax.text(xi+w/2,b_+1.2,f"{b_:.0f}",ha='center',fontsize=9,color=colG,fontweight='bold')
    ax.set_xticks(xx); ax.set_xticklabels(subs,fontsize=11)
    ax.set_ylabel("inconsistency (%)",fontsize=12); ax.set_ylim(0,65)
    ax.set_title(title,fontsize=12.5); ax.legend(fontsize=9.5,loc="upper right")
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.text(-0.20,1.03,tag,transform=ax.transAxes,fontsize=16,fontweight='bold')

axb=fig.add_subplot(gs[0,1])
subpanel(axb,'T',"#f4a6a6","#d62728","Audio inconsistency ↓\n(timeline ↔ audio)","(b)")
axc=fig.add_subplot(gs[0,2])
subpanel(axc,'R',"#ffd0a0","#ff7f0e","Answer inconsistency ↓\n(timeline ↔ answer)","(c)")

# shared legend for (a) below
fig.legend(seg_lab,loc="lower left",ncol=2,fontsize=9,frameon=False,bbox_to_anchor=(0.02,-0.08))
plt.savefig("figures/stack_plus_subtask.png",dpi=150,bbox_inches="tight")
print("saved figures/stack_plus_subtask.png")
