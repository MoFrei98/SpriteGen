"""Motivzahlen der Gegenprobe (Composer-Daten) für die Schwellen 3 bis 19, nur lesend. Ohne Vergleichswert echter Sprites.

Aufruf je Klasse: python motive_schwellen_gegenprobe.py wiese F:\\ML\\runs F:\\Projects\\PycharmProjects\\SpriteGenLM\\data\\sdxl3_hex
Der letzte Ordner dient nur als Vorlage für die Sechseckmaske.
"""
import sys,csv,time
from pathlib import Path
import numpy as np
from PIL import Image
RUNS,DATA=Path(sys.argv[2]),Path(sys.argv[3])
M=np.array([[0.4124564,0.3575761,0.1804375],[0.2126729,0.7151522,0.0721750],[0.0193339,0.1191920,0.9503041]]);WH=np.array([0.95047,1.0,1.08883])
E,K=(6/29)**3,1/(3*(6/29)**2)
def lab(rgb):
    c=np.asarray(rgb,float)/255;l=np.where(c<=0.04045,c/12.92,((c+0.055)/1.055)**2.4);x=(l@M.T)/WH
    f=np.where(x>E,np.cbrt(x),K*x+4/29);return np.stack([116*f[...,1]-16,500*(f[...,0]-f[...,1]),200*(f[...,1]-f[...,2])],-1)
def load(fs):return np.stack([np.asarray(Image.open(f).convert('RGB')) for f in fs])
def dist(a,b):
    d=(a**2).sum(1)[:,None]+(b**2).sum(1)[None]-2*a@b.T;return np.sqrt(np.maximum(d,0)/(a.shape[1]/3))
def mot(d,t):
    k=[]
    for i in range(len(d)):
        if not k or d[i,k].min()>=t:k.append(i)
    return len(k)
TH=list(range(3,20))
c=sys.argv[1]
ref=load(sorted((DATA/'train'/'wiese').glob('*.png'))[:1])[0];mask=~(ref==(255,0,255)).all(-1);out=[]
for m,s in(('gan','00100000'),('lora','00004000')):
    for sd in(0,1,2):
        x=load(sorted((RUNS/f'{m}-gegenprobe-l100-s{sd}'/'generated'/f'step_{s}'/'snap'/c).glob('*.png')));assert len(x)==500
        g=lab(x[:,mask].reshape(-1,3)).reshape(500,-1).astype(np.float32);d=dist(g,g);np.fill_diagonal(d,np.inf)
        out.append([c,m,100,sd]+[mot(d,t) for t in TH]);print(out[-1],'NN',round(float(np.median(d.min(1))),2),'exakt gleich',int((d.min(1)<0.05).sum()))
csv.writer(open('g_'+c+'.csv','w')).writerows(out)
