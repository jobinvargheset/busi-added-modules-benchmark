"""Descriptive extras for the grouped split: PU-UNet vs ResUNet by metric and seed; Dice by class; missed lesions."""
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import stats_p4 as S
rows=[]
for d in ("BUSI","BUSBRA"):
    for c in ("dice","iou","hd95"):
        a,b=S.score("PUUNet",d,c),S.score("ResUNet",d,c); lo,hi=S.boot(a-b)
        rows.append(dict(dataset=d,metric=c,n=len(a),PUUNet=a.mean(),ResUNet=b.mean(),diff=(a-b).mean(),ci_lo=lo,ci_hi=hi,p=wilcoxon(a,b).pvalue))
    for s in S.SEEDS: rows.append(dict(dataset=d,metric=f"dice_seed{s}",n=0,PUUNet=S.score("PUUNet",d,seeds=[s]).mean(),ResUNet=S.score("ResUNet",d,seeds=[s]).mean()))
t=pd.DataFrame(rows); t["diff"]=t.PUUNet-t.ResUNet; print(t.round(5).to_string()); t.to_csv(S.OUT/"10_exploratory_PUUNet_vs_ResUNet.csv",index=False)
r=[]
for m in S.ALL:
    for cl in ("benign","malignant"):
        v=[S.D[m,s,"BUSI"].query("cls==@cl").dice.mean() for s in S.SEEDS]; r.append(dict(model=m,cls=cl,dice=np.mean(v),sd=np.std(v,ddof=1)))
    v=[(S.D[m,s,"BUSI"].query("cls!='normal'").dice==0).mean() for s in S.SEEDS]; r.append(dict(model=m,cls="missed (Dice 0)",dice=np.mean(v),sd=np.std(v,ddof=1)))
    v=[(S.D[m,s,"BUSBRA"].dice==0).mean() for s in S.SEEDS]; r.append(dict(model=m,cls="BUSBRA missed",dice=np.mean(v),sd=np.std(v,ddof=1)))
r=pd.DataFrame(r); r.to_csv(S.OUT/"11_exploratory_by_class.csv",index=False); print(r.pivot(index="model",columns="cls",values="dice").round(3))
