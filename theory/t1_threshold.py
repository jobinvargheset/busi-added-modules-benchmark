"""T1: fixed threshold tau_w = w/(1+w) on saved seed-0 probabilities (PLAN_THEORY.md). Usage: python t1_threshold.py name=file.npz ..."""
import sys,json,numpy as np
W=11.648235020765972; TAU=W/(1+W); rng=np.random.default_rng(0)
def m(p,g,t):
    b=p>=t; tp=(b&g).sum((1,2)); P=b.sum((1,2)); G=g.sum((1,2)); les=G>0
    d=2*tp/np.maximum(P+G,1); pr=np.where(P>0,tp/np.maximum(P,1),np.nan); rc=tp/np.maximum(G,1)
    return dict(dice=d[les],prec=pr[les],rec=rc[les],miss=(tp[les]==0),fp_any=(P[~les]>0),fp_px=P[~les])
out={}
for a in sys.argv[1:]:
    n,f=a.split("=",1); z=np.load(f,allow_pickle=True); p=z["prob"].astype(np.float32); g=z["mask"].astype(bool)
    r={}
    for k,t in(("0.5",.5),("tau",TAU)):
        q=m(p,g,t); r[k]=dict(dice=q["dice"].mean(),prec=np.nanmean(q["prec"]),rec=q["rec"].mean(),miss=q["miss"].mean(),far=q["fp_any"].mean(),fp_med=float(np.median(q["fp_px"])),n=[len(q["dice"]),len(q["fp_any"])]); r["_"+k]=q["dice"]
    d=r.pop("_tau")-r.pop("_0.5"); b=d[rng.integers(0,len(d),(10000,len(d)))].mean(1); r["ddice"]=[d.mean(),*np.percentile(b,[2.5,97.5])]
    # observed lesion frequency by output bin against the curve eta = q/(q+w(1-q))
    e=np.linspace(0,1,11); i=np.clip(np.digitize(p.ravel(),e)-1,0,9); gg=g.ravel(); pp=p.ravel()
    r["bins"]=[[float(pp[i==k].mean()),float(gg[i==k].mean()),int((i==k).sum())] for k in range(10) if (i==k).any()]
    qf=np.sort(pp); out[n]=r
    print(n,json.dumps({k:v for k,v in r.items() if k!="bins"},default=float)); 
    for q,o,c in r["bins"]: print(f"   q {q:.3f} observed {o:.3f} theory {q/(q+W*(1-q)):.3f} n {c}")
json.dump(out,open("t1_results.json","w"),indent=1,default=float)
