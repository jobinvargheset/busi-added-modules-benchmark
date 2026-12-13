"""T2: break-even share of normal images. D, F are means over the three seeds; images are resampled."""
import pandas as pd,numpy as np,json,itertools,pathlib
R=pathlib.Path("../rerun_grouped/results/colab_output/runs"); M=["ResUNet","ResNet34UNet","PUUNet","UNetPP","UNet","AttUNet","MATPUSeg"]; rng=np.random.default_rng(0)
def load(m,t,c): return np.mean([pd.read_csv(R/f"{m}_s{s}"/f"per_image_{t}.csv").sort_values("id").pipe(c) for s in range(3)],0)
D={t:{m:load(m,t,lambda d:d[d.cls!="normal"].dice.values) for m in M} for t in("busi_test","busbra")}
F={m:load(m,"busi_test",lambda d:d[d.cls=="normal"].any_pred.astype(float).values) for m in M}
B=10000; IF=rng.integers(0,18,(B,18)); rows=[]
for t in D:
    n=len(D[t]["ResUNet"]); BD={m:np.concatenate([D[t][m][rng2] .mean(1) for rng2 in np.array_split(np.random.default_rng(1).integers(0,n,(B,n)),20)]) for m in M}
    for a,b in itertools.combinations(M,2):
        dD=D[t][a].mean()-D[t][b].mean(); dF=F[a].mean()-F[b].mean()
        if dD<0: a,b,dD,dF=b,a,-dD,-dF
        x=BD[a]-BD[b]; y=F[a][IF].mean(1)-F[b][IF].mean(1)
        pi=np.where((x>0)&(y>0),x/np.where(x+y==0,1,x+y),np.where(x<=0,np.where(y>=0,0.,np.nan),1.))   # A never better: 0; A always better: 1
        lo,hi=np.nanpercentile(pi,[2.5,97.5]); rows.append(dict(data=t,A=a,B=b,dD=dD,dF=dF,pi=dD/(dD+dF) if dF>0 else None,lo=lo,hi=hi))
r=pd.DataFrame(rows); r.to_csv("t2_breakeven.csv",index=False); print(r.round(3).to_string())
S=lambda t,m,p:(1-p)*D[t][m].mean()+p*(1-F[m].mean())
for t in D:
    for p in(0,.05,.1,.2,.5,.8): print(t,p,sorted(((round(S(t,m,p),3),m) for m in M),reverse=True)[:3])
