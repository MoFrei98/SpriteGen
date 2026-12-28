"""Vergleichswert: Motive unter 500 zufälligen echten Sprites (Composer-Daten), Schwellen 3 bis 19, nur lesend.
Die Zeile sdxl3_hex wiese dient als Kontrolle (445 bei Schwelle 10 wie im Hauptplan).
Aufruf: python motive_schwellen_composer_echt.py <Ordner data des Repos>
"""
import sys,csv
from pathlib import Path
import numpy as np
from PIL import Image
M=np.array([[0.4124564,0.3575761,0.1804375],[0.2126729,0.7151522,0.0721750],[0.0193339,0.1191920,0.9503041]]);WH=np.array([0.95047,1.0,1.08883]);E,K=(6/29)**3,1/(3*(6/29)**2)
def lab(rgb):
    c=np.asarray(rgb,float)/255;l=np.where(c<=0.04045,c/12.92,((c+0.055)/1.055)**2.4);x=(l@M.T)/WH
    f=np.where(x>E,np.cbrt(x),K*x+4/29);return np.stack([116*f[...,1]-16,500*(f[...,0]-f[...,1]),200*(f[...,1]-f[...,2])],-1)
def dist(a,b):
    d=(a**2).sum(1)[:,None]+(b**2).sum(1)[None]-2*a@b.T;return np.sqrt(np.maximum(d,0)/(a.shape[1]/3))
def mot(d,t):
    k=[]
    for i in range(len(d)):
        if not k or d[i,k].min()>=t:k.append(i)
    return len(k)
P=Path(sys.argv[1]);o=[]  # z. B. F:\\Projects\\PycharmProjects\\SpriteGenLM\\data
for ds,cl in(('sdxl3_hex',('wiese',)),('hex',('wiese','wald','feld'))):
    for c in cl:
        fs=sorted((P/ds/'train'/c).glob('*.png'));x=np.stack([np.asarray(Image.open(f).convert('RGB')) for f in fs]);m=~(x[0]==(255,0,255)).all(-1)
        a=lab(x[:,m].reshape(-1,3)).reshape(len(x),-1).astype(np.float32);d=dist(a,a);np.fill_diagonal(d,np.inf);p=np.random.default_rng(0).permutation(len(a))[:500];d=d[np.ix_(p,p)]
        r=[mot(d,t) for t in range(3,20)];print(ds,c,len(fs),r,'bei 10:',r[7],'NN',round(float(np.median(d.min(1))),1),flush=True)
        if ds=='hex':o.append([c,'echt',100,'']+r)
csv.writer(open('g_echt.csv','w')).writerows(o)
