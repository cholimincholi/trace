#!/usr/bin/env python3
"""Multiple candidate consistency figures (no GPU). TREA, 72B judge.
T=timeline-audio(↔gold/grounding), R=timeline-answer(↔own answer/faithfulness)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, json, collections, os
from matplotlib.path import Path
import matplotlib.patches as mpatches

OUT = "_figs_consistency"; os.makedirs(OUT, exist_ok=True)
def load(p):
    d=json.load(open(p)); return d['samples'] if isinstance(d,dict) and 'samples' in d else d
SFT = load("Eval/trea_2axis/sft_2axis.json")
GRPO= load("Eval/trea_2axis/grpo_2axis.json")

def bucket(x):  # 0 con->O, 1 con->X, 2 inc->O, 3 inc->X
    con = x['T'] and x['R']
    return (0 if x['E'] else 1) if con else (2 if x['E'] else 3)
BNAMES=["consistent→✓","consistent→✗","inconsistent→✓","inconsistent→✗"]
BCOL=["#2ca02c","#c7c7c7","#ff7f0e","#d62728"]

# ---------- 1) ARROW plot: inconsistency × accuracy, subtasks, SFT->GRPO ----------
def by_sub(s):
    d=collections.defaultdict(list)
    for x in s: d[x['subtask']].append(x)
    out={}
    for k,v in d.items():
        n=len(v)
        out[k]=dict(Rin=sum(1 for x in v if not x['R'])/n*100,
                    Tin=sum(1 for x in v if not x['T'])/n*100,
                    acc=sum(x['E'] for x in v)/n*100, n=n)
    return out
bs, bg = by_sub(SFT), by_sub(GRPO)
fig,ax=plt.subplots(figsize=(7,5.5))
subs=["order","count","duration"]; cols={"order":"#1f77b4","count":"#2ca02c","duration":"#d62728"}
for st in subs:
    x0,y0=bs[st]['Rin'],bs[st]['acc']; x1,y1=bg[st]['Rin'],bg[st]['acc']
    ax.annotate("",xy=(x1,y1),xytext=(x0,y0),
                arrowprops=dict(arrowstyle="-|>",color=cols[st],lw=2.2,mutation_scale=22))
    ax.scatter([x0],[y0],s=90,facecolors='white',edgecolors=cols[st],lw=2,zorder=5)
    ax.scatter([x1],[y1],s=130,color=cols[st],zorder=5,label=st)
    ax.text(x0,y0-1.5,"SFT",fontsize=8,ha='center',color=cols[st])
    ax.text(x1,y1+1.2,"GRPO",fontsize=8,ha='center',color=cols[st],fontweight='bold')
# trend across all points
xs=[bs[s]['Rin'] for s in subs]+[bg[s]['Rin'] for s in subs]
ys=[bs[s]['acc'] for s in subs]+[bg[s]['acc'] for s in subs]
m,b=np.polyfit(xs,ys,1); xr=np.linspace(min(xs)-2,max(xs)+2,10)
r=np.corrcoef(xs,ys)[0,1]
ax.plot(xr,m*xr+b,'--',color='gray',alpha=.7,label=f"trend (r={r:.2f})")
ax.set_xlabel("timeline-answer inconsistency (%)",fontsize=12)
ax.set_ylabel("accuracy (%)",fontsize=12)
ax.set_title("Less inconsistency → higher accuracy\n(arrows: SFT→GRPO per subtask)",fontsize=12)
ax.legend(fontsize=10); ax.grid(alpha=.3)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout(); plt.savefig(f"{OUT}/1_arrow.png",dpi=150,bbox_inches="tight"); plt.close()

# ---------- 2) Conditional accuracy bars + consistency-rate line ----------
def cond(s,ax_key='R'):
    c=[x for x in s if x[ax_key]]; i=[x for x in s if not x[ax_key]]
    return (sum(x['E'] for x in c)/max(len(c),1)*100,
            sum(x['E'] for x in i)/max(len(i),1)*100,
            len(c)/len(s)*100)
fig,ax=plt.subplots(figsize=(7,5))
labels=["SFT (GRA)","GRPO (TCRR)"]; x=np.arange(2); w=0.35
pc=[cond(SFT)[0],cond(GRPO)[0]]; pi=[cond(SFT)[1],cond(GRPO)[1]]; rate=[cond(SFT)[2],cond(GRPO)[2]]
b1=ax.bar(x-w/2,pc,w,label="faithful (consistent)",color="#2ca02c")
b2=ax.bar(x+w/2,pi,w,label="unfaithful (inconsistent)",color="#d62728")
for bars in (b1,b2):
    for bb in bars: ax.text(bb.get_x()+bb.get_width()/2,bb.get_height()+1,f"{bb.get_height():.0f}",ha='center',fontsize=10)
for xi,(a,c) in enumerate(zip(pc,pi)):
    ax.annotate(f"+{a-c:.0f}pp",xy=(xi,(a+c)/2),ha='center',fontsize=11,fontweight='bold',color='black')
ax.set_xticks(x); ax.set_xticklabels(labels,fontsize=11); ax.set_ylabel("accuracy (%)",fontsize=12)
ax.set_ylim(0,100); ax.set_title("Faithful predictions are far more accurate\n(gap persists; GRPO lifts both)",fontsize=12)
ax2=ax.twinx(); ax2.plot(x,rate,'o-',color="#1f77b4",lw=2.5,ms=10,label="faithful rate")
for xi,rr in enumerate(rate): ax2.text(xi,rr+1.5,f"{rr:.0f}%",ha='center',color="#1f77b4",fontweight='bold')
ax2.set_ylabel("faithful rate (%)",color="#1f77b4",fontsize=12); ax2.set_ylim(0,100)
ax2.tick_params(axis='y',colors="#1f77b4")
ax.legend(loc="upper left",fontsize=9); ax2.legend(loc="upper right",fontsize=9)
ax.spines['top'].set_visible(False)
plt.tight_layout(); plt.savefig(f"{OUT}/2_condbar.png",dpi=150,bbox_inches="tight"); plt.close()

# ---------- 3) Slopegraph: inconsistency SFT->GRPO ----------
fig,ax=plt.subplots(figsize=(6,5.5))
items=[("timeline-audio incon (T)",
        sum(1 for x in SFT if not x['T'])/len(SFT)*100, sum(1 for x in GRPO if not x['T'])/len(GRPO)*100,"#d62728"),
       ("timeline-answer incon (R)",
        sum(1 for x in SFT if not x['R'])/len(SFT)*100, sum(1 for x in GRPO if not x['R'])/len(GRPO)*100,"#ff7f0e")]
for lab,a,b_,c in items:
    ax.plot([0,1],[a,b_],'o-',color=c,lw=2.5,ms=10)
    ax.text(-0.04,a,f"{lab}\n{a:.1f}%",ha='right',va='center',fontsize=10,color=c)
    ax.text(1.04,b_,f"{b_:.1f}%",ha='left',va='center',fontsize=10,color=c,fontweight='bold')
ax.set_xlim(-0.6,1.6); ax.set_xticks([0,1]); ax.set_xticklabels(["SFT (GRA)","GRPO (TCRR)"],fontsize=12)
ax.set_ylabel("inconsistency (%)",fontsize=12); ax.set_title("GRPO reduces both inconsistencies",fontsize=13)
ax.grid(axis='y',alpha=.3)
for sp in ['top','right']: ax.spines[sp].set_visible(False)
plt.tight_layout(); plt.savefig(f"{OUT}/3_slope.png",dpi=150,bbox_inches="tight"); plt.close()

# ---------- transition matrix (match by id) ----------
gmap={x['id']:x for x in GRPO}
common=[x for x in SFT if x['id'] in gmap]
M=np.zeros((4,4))
for x in common: M[bucket(x)][bucket(gmap[x['id']])]+=1

# ---------- 4) Transition heatmap 4x4 ----------
fig,ax=plt.subplots(figsize=(7,6))
im=ax.imshow(M,cmap="Blues")
ax.set_xticks(range(4)); ax.set_yticks(range(4))
ax.set_xticklabels(BNAMES,rotation=30,ha='right',fontsize=9); ax.set_yticklabels(BNAMES,fontsize=9)
ax.set_xlabel("GRPO (TCRR)",fontsize=12); ax.set_ylabel("SFT (GRA)",fontsize=12)
for i in range(4):
    for j in range(4):
        ax.text(j,i,int(M[i][j]),ha='center',va='center',
                color="white" if M[i][j]>M.max()*0.5 else "black",fontsize=11,fontweight='bold')
ax.set_title("Sample transitions SFT→GRPO\n(off-diagonal = changed bucket)",fontsize=12)
plt.colorbar(im,fraction=0.046); plt.tight_layout()
plt.savefig(f"{OUT}/4_transition_heatmap.png",dpi=150,bbox_inches="tight"); plt.close()

# ---------- 5) Alluvial / Sankey ----------
def ribbon(ax,x0,x1,y0a,y0b,y1a,y1b,color,alpha=.55):
    verts=[(x0,y0a),(x0+(x1-x0)*0.5,y0a),(x0+(x1-x0)*0.5,y1a),(x1,y1a),
           (x1,y1b),(x0+(x1-x0)*0.5,y1b),(x0+(x1-x0)*0.5,y0b),(x0,y0b),(x0,y0a)]
    codes=[Path.MOVETO,Path.CURVE4,Path.CURVE4,Path.CURVE4,
           Path.LINETO,Path.CURVE4,Path.CURVE4,Path.CURVE4,Path.CLOSEPOLY]
    ax.add_patch(mpatches.PathPatch(Path(verts,codes),fc=color,ec='none',alpha=alpha))
fig,ax=plt.subplots(figsize=(9,6))
N=len(common); gap=N*0.03
# left/right stack positions
Lsz=M.sum(axis=1); Rsz=M.sum(axis=0)
def stack_pos(sizes):
    pos=[]; y=0
    for s in sizes: pos.append((y,y+s)); y+=s+gap
    return pos, y-gap
Lpos,Ltot=stack_pos(Lsz); Rpos,Rtot=stack_pos(Rsz)
x0,x1,bw=0,1,0.12
# draw bars
for i,(y0,y1) in enumerate(Lpos):
    ax.add_patch(mpatches.Rectangle((x0-bw,y0),bw,y1-y0,fc=BCOL[i],ec='none'))
    ax.text(x0-bw-N*0.01,(y0+y1)/2,BNAMES[i],ha='right',va='center',fontsize=9,color=BCOL[i])
for j,(y0,y1) in enumerate(Rpos):
    ax.add_patch(mpatches.Rectangle((x1,y0),bw,y1-y0,fc=BCOL[j],ec='none'))
    ax.text(x1+bw+N*0.01,(y0+y1)/2,BNAMES[j],ha='left',va='center',fontsize=9,color=BCOL[j])
# ribbons
loff=[p[0] for p in Lpos]; roff=[p[0] for p in Rpos]
for i in range(4):
    for j in range(4):
        f=M[i][j]
        if f<=0: continue
        y0a=loff[i]; y0b=loff[i]+f; loff[i]+=f
        y1a=roff[j]; y1b=roff[j]+f; roff[j]+=f
        col=BCOL[i] if i==j else ("#2ca02c" if (i==3 and j==0) else "#bbbbbb")
        al=.75 if (i==3 and j==0) else (.5 if i==j else .3)
        ribbon(ax,x0,x1,y0a,y0b,y1a,y1b,col,al)
ax.text(0.5,Ltot*1.04,"green ribbon = inconsistent→✗ (SFT) converted to consistent→✓ (GRPO)",
        ha='center',fontsize=9,color="#2ca02c",fontweight='bold')
ax.set_xlim(-0.5,1.6); ax.set_ylim(-gap,max(Ltot,Rtot)*1.07)
ax.text(x0-bw/2,-gap*1.5,"SFT (GRA)",ha='center',fontsize=12)
ax.text(x1+bw/2,-gap*1.5,"GRPO (TCRR)",ha='center',fontsize=12)
ax.axis('off'); ax.set_title("Where do samples go? SFT→GRPO bucket flow",fontsize=13)
plt.tight_layout(); plt.savefig(f"{OUT}/5_alluvial.png",dpi=150,bbox_inches="tight"); plt.close()

# ---------- 6) Stacked bar (pie alternative) ----------
fig,ax=plt.subplots(figsize=(5.5,6))
data={"SFT (GRA)":[sum(1 for x in SFT if bucket(x)==k) for k in range(4)],
      "GRPO (TCRR)":[sum(1 for x in GRPO if bucket(x)==k) for k in range(4)]}
xpos=[0,1]
for xi,(name,vals) in enumerate(data.items()):
    tot=sum(vals); bottom=0
    for k in range(4):
        h=vals[k]/tot*100
        ax.bar(xi,h,bottom=bottom,color=BCOL[k],width=0.6,
               label=BNAMES[k] if xi==0 else None)
        if h>3: ax.text(xi,bottom+h/2,f"{h:.0f}%",ha='center',va='center',
                        color='white' if k!=1 else 'black',fontweight='bold',fontsize=10)
        bottom+=h
ax.set_xticks(xpos); ax.set_xticklabels(list(data.keys()),fontsize=12)
ax.set_ylabel("share of TREA samples (%)",fontsize=12); ax.set_ylim(0,100)
ax.set_title("Consistency×correctness composition",fontsize=12)
ax.legend(fontsize=9,loc='upper center',bbox_to_anchor=(0.5,-0.08),ncol=2)
for sp in ['top','right']: ax.spines[sp].set_visible(False)
plt.tight_layout(); plt.savefig(f"{OUT}/6_stackedbar.png",dpi=150,bbox_inches="tight"); plt.close()

print("saved 6 figures to", OUT)
print("common ids:", len(common))
print("transition matrix (rows SFT bucket -> cols GRPO bucket):")
print(M.astype(int))
