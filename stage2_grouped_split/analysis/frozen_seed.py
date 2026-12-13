"""Exploratory (added 13 Dec 2026, after the results were known). In MATPUSeg_s1 the validation Dice is identical from epoch 30 on, with a finite
loss: the weights no longer changed. The run stays in the planned analysis (DESIGN_GROUPED.md: no run is dropped). Here the comparisons are repeated
with the composite network averaged over seeds 0 and 2. A = comparators over all 3 seeds (reported); B = comparators over seeds 0 and 2 (check)."""
import pathlib,numpy as np,pandas as pd
from scipy.stats import wilcoxon
R=pathlib.Path(__file__).resolve().parent.parent/"results"; C=R/"colab_output/runs"
BK=["PUUNet","ResUNet","UNet","AttUNet","UNetPP","ResNet34UNet"]; AB=["MATPUSeg_noPU","MATPUSeg_noDAG","MATPUSeg_noTF","MATPUSeg_noMCD","MATPUSeg_BCEDice"]
def load(m,f,seeds):
    d=[]
    for s in seeds:
        x=pd.read_csv(C/f"{m}_s{s}/per_image_{f}.csv").set_index("id")
        if f=="busi_test": x=x[x.cls!="normal"]
        d.append(x.dice)
    d=pd.concat(d,axis=1); assert d.notna().all().all(); return d.mean(axis=1)
def holm(p):
    o=np.argsort(p); a=np.empty(len(p)); c=0
    for i,j in enumerate(o): c=max(c,min(1,(len(p)-i)*p[j])); a[j]=c
    return a
out=[]
for ver,seeds in (("A",(0,1,2)),("B",(0,2))):
    for fam,f,ks in (("primary","busi_test",BK),("secondary","busbra",BK),("ablation","busi_test",AB),("ablation_busbra","busbra",AB)):
        a=load("MATPUSeg",f,(0,2)); L=[]
        for k in ks:
            b=load(k,f,seeds).loc[a.index]; d=(a-b).values; rng=np.random.default_rng(2026); i=np.array([d[rng.integers(0,len(d),len(d))].mean() for _ in range(10000)]); lo,hi=np.percentile(i,[2.5,97.5])
            L.append(dict(version=ver,family=fam,vs=k,n=len(d),matpuseg=a.mean(),other=b.mean(),diff=d.mean(),ci_lo=lo,ci_hi=hi,p=wilcoxon(d).pvalue))
        L=pd.DataFrame(L); L["p_holm"]=holm(L.p.values); L["verdict"]=["no difference shown" if not(q<.05 and (l>0 or h<0)) else "MATPUSeg better" if l>0 else "MATPUSeg worse" for q,l,h in zip(L.p_holm,L.ci_lo,L.ci_hi)]; out.append(L)
o=pd.concat(out); o.to_csv(R/"statistics/14_exploratory_without_frozen_seed.csv",index=False); print(o.round(4).to_string())
