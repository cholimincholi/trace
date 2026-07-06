#!/usr/bin/env python3
"""2-column figure: (a) H2 mechanism = consistency gates correctness,
(b) H3 refinement = reducing inconsistency tracks rising accuracy (TCRR).
TREA, 72B judge. R-axis (faithfulness, gold-independent) as primary."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, json, collections

def load(p):
    d=json.load(open(p)); return d['samples'] if isinstance(d,dict) and 'samples' in d else d
SFT = load("Eval/trea_2axis/sft_2axis.json")
GRPO= load("Eval/trea_2axis/grpo_2axis.json")

fig, (axa, axb) = plt.subplots(1, 2, figsize=(13, 5))

# ---------- (a) H2: conditional accuracy (consistency gates correctness) ----------
def cond(s, k='R'):
    c=[x for x in s if x[k]]; i=[x for x in s if not x[k]]
    return (sum(x['E'] for x in c)/max(len(c),1)*100,
            sum(x['E'] for x in i)/max(len(i),1)*100, len(c), len(i))
sc=cond(SFT); gc=cond(GRPO)
x=np.arange(2); w=0.36
faith=[sc[0],gc[0]]; unf=[sc[1],gc[1]]
b1=axa.bar(x-w/2, faith, w, color="#2ca02c", label="faithful  (timeline-consistent)")
b2=axa.bar(x+w/2, unf,   w, color="#d62728", label="unfaithful (inconsistent)")
for bb in list(b1)+list(b2):
    axa.text(bb.get_x()+bb.get_width()/2, bb.get_height()+1.3,
             f"{bb.get_height():.0f}", ha='center', fontsize=11)
for xi,(f,u) in enumerate(zip(faith,unf)):
    axa.annotate("", xy=(xi-w/2, f-1), xytext=(xi+w/2, u+1),
                 arrowprops=dict(arrowstyle="<->", color='black', lw=1.3))
    axa.text(xi, (f+u)/2, f"+{f-u:.0f}pp", ha='center', va='center',
             fontsize=12, fontweight='bold',
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray"))
axa.set_xticks(x); axa.set_xticklabels(["SFT (GRA)","GRPO (TCRR)"], fontsize=12)
axa.set_ylabel("accuracy (%)", fontsize=12); axa.set_ylim(0,100)
axa.set_title("Correctness is gated by timeline consistency", fontsize=12.5)
axa.legend(fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5,-0.10), ncol=1, frameon=False)
axa.spines['top'].set_visible(False); axa.spines['right'].set_visible(False)
axa.text(-0.14, 1.04, "(a)", transform=axa.transAxes, fontsize=16, fontweight='bold')

# ---------- (b) H3: inconsistency x accuracy, SFT->GRPO arrows + trend ----------
def by_sub(s):
    d=collections.defaultdict(list)
    for x in s: d[x['subtask']].append(x)
    return {k:dict(Rin=sum(1 for z in v if not z['R'])/len(v)*100,
                   acc=sum(z['E'] for z in v)/len(v)*100) for k,v in d.items()}
bs, bg = by_sub(SFT), by_sub(GRPO)
subs=["order","count","duration"]; cols={"order":"#1f77b4","count":"#2ca02c","duration":"#d62728"}
for st in subs:
    x0,y0=bs[st]['Rin'],bs[st]['acc']; x1,y1=bg[st]['Rin'],bg[st]['acc']
    axb.annotate("", xy=(x1,y1), xytext=(x0,y0),
                 arrowprops=dict(arrowstyle="-|>", color=cols[st], lw=2.4, mutation_scale=22))
    axb.scatter([x0],[y0], s=80, facecolors='white', edgecolors=cols[st], lw=2, zorder=5)
    axb.scatter([x1],[y1], s=130, color=cols[st], zorder=5, label=st)
    axb.text(x0, y0-2.0, "SFT", fontsize=8, ha='center', color=cols[st])
    axb.text(x1, y1+1.4, "GRPO", fontsize=8, ha='center', color=cols[st], fontweight='bold')
xs=[bs[s]['Rin'] for s in subs]+[bg[s]['Rin'] for s in subs]
ys=[bs[s]['acc'] for s in subs]+[bg[s]['acc'] for s in subs]
m,b=np.polyfit(xs,ys,1); xr=np.linspace(min(xs)-3,max(xs)+3,10)
r=np.corrcoef(xs,ys)[0,1]
axb.plot(xr, m*xr+b, '--', color='gray', alpha=.7, label=f"trend  (r={r:.2f})")
axb.set_xlabel("timeline-answer inconsistency (%)", fontsize=12)
axb.set_ylabel("accuracy (%)", fontsize=12)
axb.set_title("Less inconsistency → higher accuracy\n(TCRR moves every subtask ↖)", fontsize=12.5)
axb.legend(fontsize=9.5, loc="lower left"); axb.grid(alpha=.3)
axb.spines['top'].set_visible(False); axb.spines['right'].set_visible(False)
axb.text(-0.14, 1.04, "(b)", transform=axb.transAxes, fontsize=16, fontweight='bold')

plt.tight_layout()
plt.savefig("figures/h2h3_2col.png", dpi=150, bbox_inches="tight")
print("saved figures/h2h3_2col.png")
