"""Exploratory: BUS-BRA lesion Dice by lesion size. The true area comes from the saved metrics: TP = precision*pred_px, area = TP/recall.
Also writes the per-seed operating points. Output: results/statistics/12_*.csv and 13_*.csv"""
import pandas as pd,numpy as np,pathlib
R=pathlib.Path(__file__).parent.parent/"rerun_grouped/results"; T=R/"statistics"
M=["ResUNet","ResNet34UNet","PUUNet","UNetPP","UNet","AttUNet","MATPUSeg"]
L=[]
for m in M:
    for s in range(3):
        d=pd.read_csv(R/f"colab_output/runs/{m}_s{s}/per_image_busbra.csv"); d["model"]=m; d["seed"]=s
        d["area"]=np.where(d.dice>0,d.precision*d.pred_px/d.recall,np.nan)
        if "wrong_px" in d:   # second route: errors = FN+FP, so area = wrong + 2*TP - pred (the only route when every run missed the lesion)
            tp=(d.precision.fillna(0)*d.pred_px).round(); d["area2"]=d.wrong_px+2*tp-d.pred_px; ok=d.area.notna(); assert (d.area-d.area2)[ok].abs().max()<1e-3; d["area"]=d.area.fillna(d.area2)
        L.append(d)
d=pd.concat(L); g=d.groupby("id").area; spread=(g.max()-g.min()).max(); print("images",g.ngroups,"largest disagreement between runs (px)",spread); assert spread<1e-3
a=g.median().round(); print("images without a known area:",a.isna().sum()); assert a.notna().all()
q=pd.qcut(a,5,labels=[1,2,3,4,5]); d["fifth"]=d.id.map(q); info=a.groupby(q,observed=True).agg(["size","min","max"]); print(info)
per=d.groupby(["model","id","fifth"],observed=True).dice.mean().reset_index(); t=per.pivot_table(index="model",columns="fifth",values="dice",observed=True).loc[M]
ov=per.groupby("model").dice.mean().loc[M]; chk=pd.read_csv(T/"2_secondary_BUSBRA.csv").set_index("vs"); assert all(abs(ov[m]-chk.loc[m].other)<1e-6 for m in M[:-1]) and abs(ov["MATPUSeg"]-chk.matpuseg.iloc[0])<1e-6
t.columns=[f"fifth{c}" for c in t.columns]; t.to_csv(T/"12_exploratory_BUSBRA_by_size.csv"); info.to_csv(T/"12b_size_fifths.csv"); print(t.round(3))
r=pd.read_csv(R/"colab_output/runs_partAB.csv"); o=r[r.model.isin(M)][["model","seed","busi_test.dice_lesion","busbra.dice_lesion","busi_test.normal_fp_rate"]]; o.columns=["model","seed","busi","busbra","fa"]; o.to_csv(T/"13_operating_points.csv",index=False); print(o.groupby("model").mean().round(3))
w=per.pivot(index="id",columns="model",values="dice"); rng=np.random.default_rng(2026)
for k in range(1,6):
    x=(w.MATPUSeg-w.ResUNet)[q[w.index]==k].values; b=rng.choice(x,(10000,len(x))).mean(1); print(k,len(x),round(x.mean(),3),np.percentile(b,[2.5,97.5]).round(3))
print("without the stalled run (composite seeds 0 and 2)")   # exploratory, see rerun_grouped/analysis/frozen_seed.py
w2=d[(d.model=="MATPUSeg")&(d.seed!=1)].groupby("id").dice.mean(); rows=[]
for k in range(1,6):
    x=(w2-w.ResUNet)[q[w.index]==k].values; b=rng.choice(x,(10000,len(x))).mean(1); rows.append([k,len(x),w2[q[w2.index]==k].mean(),x.mean(),*np.percentile(b,[2.5,97.5])])
o=pd.DataFrame(rows,columns=["fifth","n","composite","diff","ci_lo","ci_hi"]); o.to_csv(T/"15_exploratory_size_without_frozen_seed.csv",index=False); print(o.round(3).to_string())
