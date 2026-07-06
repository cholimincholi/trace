#!/usr/bin/env python3
"""(a) stacked outcome taxonomy (T,E); (b) timeline-audio inconsistency per subtask;
   (c) timeline-answer inconsistency per subtask, split into 2 cells.
   Color = model (GRA=SFT light / TCRR=GRPO dark) consistently across (b),(c).
   T=timeline↔audio(gold), E=answer correct."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, json, collections
from matplotlib.patches import Patch

def load(p):
    d=json.load(open(p)); return d['samples'] if isinstance(d,dict) and 'samples' in d else d
SFT=load("Eval/trea_2axis/sft_2axis.json"); GRPO=load("Eval/trea_2axis/grpo_2axis.json")

GRA_C="#ffbb78"; TCRR_C="#ff7f0e"   # model colors (shared b,c)

def cats(s):
    n=len(s)
    cor =sum(1 for x in s if x['T'] and x['E'])/n*100        # t✓ a✓
    txav=sum(1 for x in s if not x['T'] and x['E'])/n*100    # t✗ a✓
    toax=sum(1 for x in s if x['T'] and not x['E'])/n*100    # t✓ a✗
    aud =sum(1 for x in s if not x['T'] and not x['E'])/n*100# t✗ a✗
    return [cor,txav,toax,aud]
seg_lab=["correct  (timeline ✓, answer ✓)",
         "timeline-answer inconsistency  (timeline ✗, answer ✓)",
         "timeline-answer inconsistency  (timeline ✓, answer ✗)",
         "timeline-audio inconsistency  (timeline ✗, answer ✗)"]
seg_col=["#2ca02c","#ffbb78","#ff7f0e","#d62728"]

def by_sub(s):
    d=collections.defaultdict(list)
    for x in s: d[x['subtask']].append(x)
    out={}
    for k,v in d.items():
        n=len(v)
        out[k]=dict(aud =sum(1 for z in v if not z['T'] and not z['E'])/n*100,
                    txav=sum(1 for z in v if not z['T'] and z['E'])/n*100,
                    toax=sum(1 for z in v if z['T'] and not z['E'])/n*100)
    return out
cs,cg=by_sub(SFT),by_sub(GRPO); subs=["order","count","duration"]

fig=plt.figure(figsize=(15,5))
gs=fig.add_gridspec(1,3,width_ratios=[0.9,1,1.05],wspace=0.32)

# ---- (a) stacked ----
axa=fig.add_subplot(gs[0,0])
models=[("GRA (SFT)",cats(SFT)),("TCRR (GRPO)",cats(GRPO))]
for xi,(name,vals) in enumerate(models):
    bottom=0
    for k in range(4):
        axa.bar(xi,vals[k],bottom=bottom,color=seg_col[k],width=0.62,edgecolor='white',linewidth=0.6)
        if vals[k]>3.5:
            axa.text(xi,bottom+vals[k]/2,f"{vals[k]:.0f}",ha='center',va='center',color='white',fontweight='bold',fontsize=10.5)
        bottom+=vals[k]
axa.set_xticks([0,1]); axa.set_xticklabels([m[0] for m in models],fontsize=11)
axa.set_ylabel("share of TREA samples (%)",fontsize=12); axa.set_ylim(0,100)
axa.set_title("Per-sample outcome taxonomy",fontsize=12.5)
axa.spines['top'].set_visible(False); axa.spines['right'].set_visible(False)
axa.text(-0.26,1.03,"(a)",transform=axa.transAxes,fontsize=16,fontweight='bold')

# ---- (b) timeline-audio inconsistency ----
axb=fig.add_subplot(gs[0,1])
xx=np.arange(len(subs)); w=0.34
aS=[cs[s]['aud'] for s in subs]; aG=[cg[s]['aud'] for s in subs]
axb.bar(xx-w/2,aS,w,color=GRA_C); axb.bar(xx+w/2,aG,w,color=TCRR_C)
for xi,(a,b_) in enumerate(zip(aS,aG)):
    axb.text(xi-w/2,a+0.6,f"{a:.0f}",ha='center',fontsize=9,color='#444')
    axb.text(xi+w/2,b_+0.6,f"{b_:.0f}",ha='center',fontsize=9,color='#444',fontweight='bold')
axb.set_xticks(xx); axb.set_xticklabels(subs,fontsize=11)
axb.set_ylabel("share of subtask (%)",fontsize=12); axb.set_ylim(0,45)
axb.set_title("Timeline-audio inconsistency\n(timeline ✗, answer ✗)",fontsize=12)
axb.legend(handles=[Patch(color=GRA_C,label="GRA (SFT)"),Patch(color=TCRR_C,label="TCRR (GRPO)")],fontsize=9.5,loc="upper right")
axb.spines['top'].set_visible(False); axb.spines['right'].set_visible(False)
axb.text(-0.20,1.03,"(b)",transform=axb.transAxes,fontsize=16,fontweight='bold')

# ---- (c) timeline-answer inconsistency, split into 2 cells; color=model ----
axc=fig.add_subplot(gs[0,2])
comps=[("txav","t✗, a✓"),("toax","t✓, a✗")]
bw=0.16
for xi,s in enumerate(subs):
    for ci,(key,clab) in enumerate(comps):
        base=xi + (-0.20 if ci==0 else 0.20)
        gpos=base-bw/2-0.01; tpos=base+bw/2+0.01
        vg=cs[s][key]; vt=cg[s][key]
        axc.bar(gpos,vg,bw,color=GRA_C); axc.bar(tpos,vt,bw,color=TCRR_C)
        axc.text(gpos,vg+0.5,f"{vg:.0f}",ha='center',fontsize=8,color='#444')
        axc.text(tpos,vt+0.5,f"{vt:.0f}",ha='center',fontsize=8,color='#444',fontweight='bold')
        axc.text(base,-1.5,clab,ha='center',va='top',fontsize=8,color='#555',clip_on=False)
        axc.text(xi,-6.0,s,ha='center',va='top',fontsize=11,clip_on=False)
axc.set_xticks([]); axc.set_xlim(-0.55,2.55)
axc.set_ylabel("share of subtask (%)",fontsize=12); axc.set_ylim(0,45)
axc.set_title("Timeline-answer inconsistency\n(split by cell)",fontsize=12)
axc.legend(handles=[Patch(color=GRA_C,label="GRA (SFT)"),Patch(color=TCRR_C,label="TCRR (GRPO)")],fontsize=9.5,loc="upper right")
axc.spines['top'].set_visible(False); axc.spines['right'].set_visible(False)
axc.text(-0.20,1.03,"(c)",transform=axc.transAxes,fontsize=16,fontweight='bold')

fig.legend(seg_lab,loc="lower center",ncol=2,fontsize=9.5,frameon=False,bbox_to_anchor=(0.5,-0.16))
plt.savefig("figures/stack_taxonomy.png",dpi=150,bbox_inches="tight")
print("saved figures/stack_taxonomy.png")
for name,v in models: print(name, dict(zip(["correct","t✗a✓","t✓a✗","t✗a✗"],[round(x,1) for x in v])))
