"""Independent recheck of confirm_results.json and post hoc analyses (Dice-optimal operating point, break-even share of the threshold change).
usage: post_confirm.py <folder with confirm_runs.json>"""
import json,sys,pathlib,numpy as np
d=pathlib.Path(sys.argv[1]); R=json.load(open(d/"confirm_runs.json")); C=json.load(open(d/"confirm_results.json")); S=[3,4,5]; rng=np.random.default_rng(7)
M=["ResUNet","MATPUSeg","PUUNet","ResNet34UNet","ResUNet_BCEDice"]; out={}
for ds,n in(("busi_test",115),("busbra",1875),("val",57)):
    ids={json.dumps(r[ds]["ids"]) for r in R.values()}; G={json.dumps(r[ds]["G_P5_TP5_Pw_TPw"][0]) for r in R.values()}
    assert len(ids)==1 and len(G)==1 and len(json.loads(ids.pop()))==n,(ds,len(ids),len(G))
def per(m,ds):
    """loop version: Dice per lesion image [threshold, seed, image] and false-alarm flags per normal image"""
    D=[[],[]];F=[[],[]]
    for s in S:
        rows=list(zip(*R[f"{m}_s{s}"][ds]["G_P5_TP5_Pw_TPw"]))
        for k in(0,1):
            D[k].append([2*r[2+2*k]/(r[0]+r[1+2*k]) for r in rows if r[0]>0]); F[k].append([float(r[1+2*k]>0) for r in rows if r[0]==0])
    return np.array(D),np.array(F) if F[0][0] else None
for m in M:
    o={}; Db,F=per(m,"busi_test"); Dx,_=per(m,"busbra"); T=C["models"][m]
    for k,n in enumerate(("0.5","tau_w")):
        assert abs(Db[k].mean()-T[n]["dice_busi"])<1e-9 and abs(Dx[k].mean()-T[n]["dice_busbra"])<1e-9 and abs(F[k].mean()-T[n]["far"])<1e-9
    f=F.mean(1)
    for ds,D in(("busi_test",Db),("busbra",Dx)):
        x=D.mean(1); loss=x[0]-x[1]; gain=f[0]-f[1]; be=lambda a,b: np.where(a<=0,0,np.where(b<=0,1,a/np.where(a+b==0,1,a+b)))
        i=rng.integers(0,x.shape[1],(10000,x.shape[1])); j=rng.integers(0,18,(10000,18)); b=be(loss[i].mean(1),gain[j].mean(1))
        o["breakeven_"+ds]=[float(be(loss.mean(),gain.mean())),*map(float,np.percentile(b,[2.5,97.5]))]
        bn=sum(np.array(R[f"{m}_s{s}"][ds]["bin_n"],float) for s in S); bp=sum(np.array(R[f"{m}_s{s}"][ds]["bin_pos"],float) for s in S); K=len(bn)
        P=bn[::-1].cumsum()[::-1]; TP=bp[::-1].cumsum()[::-1]; dc=2*TP/(P+bp.sum()); t=int(dc.argmax()); lo,hi=max(0,t-3),min(K,t+3)
        o["pooled_"+ds]=dict(bins=K,best_thr=t/K,best=float(dc[t]),half=float(dc[t]/2),freq_at_best=float(bp[lo:hi].sum()/bn[lo:hi].sum()),at05=float(dc[K//2]),at92=float(dc[round(.92*K)]),
            freq_05=float(bp[45:55].sum()/bn[45:55].sum()),freq_tau=float(bp[90:94].sum()/bn[90:94].sum()),freq_above_tau=float(bp[92:].sum()/bn[92:].sum()))
        o["curve_"+ds]=[float(a/b) if b else None for a,b in zip(bp.reshape(-1,10).sum(1),bn.reshape(-1,10).sum(1))]
    ds="busbra"; o["freq_busbra_seeds"]=[float(sum(R[f"{m}_s{s}"][ds]["bin_pos"][45:55])/sum(R[f"{m}_s{s}"][ds]["bin_n"][45:55])) for s in S]
    o["far_seeds"]=F.mean(2).tolist(); out[m]=o
json.dump(out,open(d/"post_confirm.json","w"),indent=1); print("RECHECK PASSED")
for m in M: print(m); [print("  ",k,v if not isinstance(v,dict) else {a:round(b,3) for a,b in v.items()}) for k,v in out[m].items()]
A=[(m,s) for m in M for s in S]
for m in M: print(m,"scale start/min/last",[(R[f"{m}_s{s}"]["hist"][0]["scale"],min(h["scale"] for h in R[f"{m}_s{s}"]["hist"]),R[f"{m}_s{s}"]["hist"][-1]["scale"]) for s in S],{k for k in R[f"{m}_s3"]["hist"][0]})
