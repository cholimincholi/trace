#!/usr/bin/env python3
"""(a) stacked taxonomy; (b) 2D plane: x=timeline-audio incon, y=timeline-answer incon,
   per subtask, GRA(SFT)->TCRR(GRPO) arrows. Ideal = toward origin."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, json, collections

def load(p):
    d=json.load(open(p)); return d['samples'] if isinstance(d,dict) and 'samples' in d else d
SFT=load("Eval/trea_2axis/sft_2axis.json"); GRPO=load("Eval/trea_2axis/grpo_2axis.json")

def cats(s):
    n=len(s)
    cor =sum(1 for x in s if x['T'] and x['E'])/n*100
    txav=sum(1 for x in s if not x['T'] and x['E'])/n*100
    toax=sum(1 for x in s if x['T'] and not x['E'])/n*100
    aud =sum(1 for x in s if not x['T'] and not x['E'])/n*100
    return [cor,txav,toax,aud]
seg_lab=["correct  (timeline ✓, answer ✓)",
         "timeline-answer incon: timeline ✗, answer ✓",
         "timeline-answer incon: timeline ✓, answer ✗",
         "timeline-audio incon: timeline ✗ → answer ✗"]
seg_col=["#2ca02c","#ffbb78","#ff7f0e","#d62728"]

def by_sub(s):
    d=collections.defaultdict(list)
    for x in s: d[x['subtask']].append(x)
    out={}
    for k,v in d.items():
        n=len(v)
        out[k]=dict(aud =sum(1 for z in v if not z['T'] and not z['E'])/n*100,   # x
                    ans =sum(1 for z in v if z['T']!=z['E'])/n*100)               # y (mismatch)
    return out
cs,cg=by_sub(SFT),by_sub(GRPO); subs=["order","count","duration"]
cols={"order":"#1f77b4","count":"#2ca02c","duration":"#d62728"}

fig=plt.figure(figsize=(11,5))
gs=fig.add_gridspec(1,2,width_ratios=[0.85,1.1],wspace=0.30)

# ---- (a) stacked ----
axa=fig.add_subplot(gs[0,0])
models=[("SFT (GRA)",cats(SFT)),("GRPO (TCRR)",cats(GRPO))]
for xi,(name,vals) in enumerate(models):
    bottom=0
    for k in range(4):
        axa.bar(xi,vals[k],bottom=bottom,color=seg_col[k],width=0.62,edgecolor='white',linewidth=0.6)
        if vals[k]>3.5:
            axa.text(xi,bottom+vals[k]/2,f"{vals[k]:.0f}",ha='center',va='center',color='white',fontweight='bold',fontsize=10.5)
        bottom+=vals[k]
axa.set_xticks([0,1]); axa.set_xticklabels([m[0] for m in models],fontsize=11)
axa.set_ylabel("share of TREA samples (%)",fontsize=12); axa.set_ylim(0,100)
axa.set_title("(timeline, answer) taxonomy",fontsize=12.5)
axa.spines['top'].set_visible(False); axa.spines['right'].set_visible(False)
axa.text(-0.26,1.03,"(a)",transform=axa.transAxes,fontsize=16,fontweight='bold')

# ---- (b) 2D plane ----
axb=fig.add_subplot(gs[0,1])
for st in subs:
    x0,y0=cs[st]['aud'],cs[st]['ans']; x1,y1=cg[st]['aud'],cg[st]['ans']
    axb.annotate("",xy=(x1,y1),xytext=(x0,y0),
                 arrowprops=dict(arrowstyle="-|>",color=cols[st],lw=2.2,mutation_scale=20))
    axb.scatter([x0],[y0],s=90,facecolors='white',edgecolors=cols[st],lw=2,zorder=5)
    axb.scatter([x1],[y1],s=140,color=cols[st],zorder=5,label=st)
    axb.text(x0+0.4,y0+0.6,"GRA",fontsize=8,color=cols[st])
    axb.text(x1+0.4,y1+0.6,"TCRR",fontsize=8,color=cols[st],fontweight='bold')
axb.set_xlabel("timeline-audio inconsistency  (timeline ✗ → answer ✗) %",fontsize=11)
axb.set_ylabel("timeline-answer inconsistency\n(timeline·answer mismatch) %",fontsize=11)
axb.set_title("Both error types per subtask  (GRA → TCRR)",fontsize=12.5)
axb.legend(fontsize=10,loc="lower right",title="subtask")
axb.grid(alpha=.3)
axb.annotate("better\n(toward origin)",xy=(2,18),fontsize=9,color='gray',ha='left')
axb.spines['top'].set_visible(False); axb.spines['right'].set_visible(False)
axb.text(-0.16,1.03,"(b)",transform=axb.transAxes,fontsize=16,fontweight='bold')

fig.legend(seg_lab,loc="lower center",ncol=2,fontsize=9,frameon=False,bbox_to_anchor=(0.32,-0.20))
plt.savefig("figures/taxonomy_2d.png",dpi=150,bbox_inches="tight")
print("saved figures/taxonomy_2d.png")
for s in subs: print(f"{s}: GRA(aud {cs[s]['aud']:.1f}, ans {cs[s]['ans']:.1f}) -> TCRR(aud {cg[s]['aud']:.1f}, ans {cg[s]['ans']:.1f})")
