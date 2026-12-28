import numpy as np, pandas as pd
from pathlib import Path
from PIL import Image
from matplotlib.figure import Figure
import matplotlib; matplotlib.rcParams["font.family"]=["Arial","DejaVu Sans"]
from spritegen.evaluation.palette import srgb_to_lab
R=Path("F:/ML/runs"); D=Path("data/sdxl3_hex/train"); OUT=Path("outputs/figures/haupt")
def load(p,n=500): return np.stack([np.asarray(Image.open(f).convert("RGB")) for f in sorted(p.glob("*.png"))[:n]])
def dist(x):
    m=~(x[0]==(255,0,255)).all(-1) if MASK is None else MASK
    a=srgb_to_lab(x[:,m].reshape(-1,3)).reshape(len(x),-1).astype(np.float32)
    s=(a**2).sum(1); d=np.sqrt(np.maximum(s[:,None]+s[None]-2*a@a.T,0)/m.sum()); np.fill_diagonal(d,0); return d
MASK=~(load(D/"haus",1)[0]==(255,0,255)).all(-1)
def groups(d,t):
    kept=[]
    for i in range(len(d)):
        if not kept or d[i,kept].min()>=t: kept.append(i)
    return kept, np.array(kept)[d[:,kept].argmin(1)]
P={"gan":"generated/step_00100000/snap","lora":"generated/step_00004000/snap"}
print("Motive je Schwelle, Mittel ueber 3 Seeds, 100 %")
for cls in("wiese","wald","feld","haus"):
    real=dist(load(D/cls)); row=[]
    gd=[dist(load(R/f"gan-haupt-l100-s{s}"/P["gan"]/cls)) for s in(0,1,2)]; ld=dist(load(R/"lora-haupt-l100-s2"/P["lora"]/cls))
    for t in(3,4,6,8,10,12,15,19):
        row.append(f"{t}: {np.mean([len(groups(g,t)[0]) for g in gd]):.0f}/{len(groups(ld,t)[0])}/{len(groups(real,t)[0])}")
    print(cls,"(GAN/LoRA/echt)  "," | ".join(row))
x=load(R/"gan-haupt-l100-s2"/P["gan"]/"haus"); d=dist(x); kept,lab=groups(d,10)
sizes=sorted(((int((lab==k).sum()),k) for k in kept),reverse=True); print("Schwelle 10, Seed 2, Haus:",[n for n,_ in sizes])
show=sizes[:8]; rng=np.random.default_rng(0)
fig=Figure(figsize=(6.3,0.86*len(show)),dpi=200,facecolor="white"); axes=fig.subplots(len(show),8)
for r,(n,k) in enumerate(show):
    m=np.flatnonzero(lab==k); pick=rng.choice(m,min(7,len(m)),replace=False)
    axes[r,0].text(1,.5,f"{n} von 500",ha="right",va="center",fontsize=9,color="#0b0b0b"); 
    for c in range(8): axes[r,c].axis("off")
    for c,i in enumerate(pick):
        im=x[i].copy(); im[~MASK]=255; axes[r,c+1].imshow(im,interpolation="nearest")
fig.subplots_adjust(0.01,0.01,0.99,0.99,0.06,0.06); fig.savefig(OUT/"abb8_haus_motive_gan.png")
print("Anteil der groessten 8 Motive:",sum(n for n,_ in show)/500)
