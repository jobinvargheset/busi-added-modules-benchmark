"""Confirmatory analysis, hypotheses C1-C6 of PLAN_THEORY.md (Amendment 1). Written and committed before the runs finished.
usage: analyze_confirm.py <text or .ipynb with the printed @@ lines> <output folder>"""
import sys,json,base64,zlib,pathlib,re,numpy as np
src,out=pathlib.Path(sys.argv[1]),pathlib.Path(sys.argv[2]); out.mkdir(exist_ok=True)
t=src.read_text(encoding="utf8")
if src.suffix==".ipynb": t="".join("".join(o.get("text",[])) for c in json.loads(t)["cells"] for o in c.get("outputs",[]))
P={}
for l in t.splitlines():
    m=re.match(r"@@(\S+) (\d+)/(\d+) (\S+)",l)
    if m: P.setdefault(m[1],{})[int(m[2])]=(int(m[3]),m[4])
R={}
for r,p in P.items():
    n=next(iter(p.values()))[0]
    if len(p)==n: R[r]=json.loads(zlib.decompress(base64.b85decode("".join(p[i][1] for i in range(1,n+1)))))
    else: print("INCOMPLETE",r,len(p),"/",n)
json.dump(R,open(out/"confirm_runs.json","w")); rng=np.random.default_rng(2026); B=10000
W4=["ResUNet","MATPUSeg","PUUNet","ResNet34UNet"]; seeds=sorted({r["seed"] for r in R.values()}); res={"runs":sorted(R),"seeds":seeds}
def arr(m,ds,s): return np.array(R[f"{m}_s{s}"][ds]["G_P5_TP5_Pw_TPw"],float)
def dice(m,ds,k):      # k: 0 = threshold 0.5, 1 = tau_w; per-image lesion Dice averaged over seeds
    D=[]
    for s in seeds:
        a=arr(m,ds,s); L=a[0]>0; D.append(2*a[2+2*k][L]/(a[1+2*k][L]+a[0][L]))
    return np.mean(D,0)
def ci(d): b=d[rng.integers(0,len(d),(B,len(d)))].mean(1); return [float(d.mean()),*map(float,np.percentile(b,[2.5,97.5]))]
def normals(m,k): return np.array([arr(m,"busi_test",s)[1+2*k][arr(m,"busi_test",s)[0]==0] for s in seeds])   # seeds x 18 false areas
M=[m for m in W4+["ResUNet_BCEDice"] if all(f"{m}_s{s}" in R for s in seeds)]; T={}
for m in M:
    d={}
    for k,n in((0,"0.5"),(1,"tau_w")):
        N=normals(m,k); d[n]=dict(dice_busi=float(dice(m,"busi_test",k).mean()),dice_busbra=float(dice(m,"busbra",k).mean()),dice_busi_seeds=[],far=float((N>0).mean()),far_seeds=(N>0).mean(1).tolist(),median_area=float(np.median(N)))
        for s in seeds:
            a=arr(m,"busi_test",s); L=a[0]>0; d[n]["dice_busi_seeds"].append(float((2*a[2+2*k][L]/(a[1+2*k][L]+a[0][L])).mean()))
        for ds in("busi_test","busbra"):
            pr=[];rc=[];ms=[]
            for s in seeds:
                a=arr(m,ds,s); L=a[0]>0; p,tp,g=a[1+2*k][L],a[2+2*k][L],a[0][L]; pr.append(np.where(p>0,tp/np.maximum(p,1),0).mean()); rc.append((tp/g).mean()); ms.append((tp==0).mean())
            d[n].update({f"precision_{ds}":float(np.mean(pr)),f"recall_{ds}":float(np.mean(rc)),f"missed_{ds}":float(np.mean(ms))})
    d["change"]={ds:ci(dice(m,ds,1)-dice(m,ds,0)) for ds in("busi_test","busbra")}
    bn=sum(np.array(R[f"{m}_s{s}"]["busi_test"]["bin_n"]) for s in seeds); bp=sum(np.array(R[f"{m}_s{s}"]["busi_test"]["bin_pos"]) for s in seeds)
    d["freq_45_55"]=float(bp[45:55].sum()/bn[45:55].sum()); d["freq_45_55_seeds"]=[float(sum(R[f"{m}_s{s}"]["busi_test"]["bin_pos"][45:55])/sum(R[f"{m}_s{s}"]["busi_test"]["bin_n"][45:55])) for s in seeds]
    d["runs"]=[dict(seed=s,best_epoch=R[f"{m}_s{s}"]["best_epoch"],epochs=R[f"{m}_s{s}"]["epochs_run"],best_val=R[f"{m}_s{s}"]["best_val_dice"],nonfinite=sum(h["nonfinite"] for h in R[f"{m}_s{s}"]["hist"]),min_scale=min(h["scale"] for h in R[f"{m}_s{s}"]["hist"]),
        longest_constant_val=max((len(x) for x in re.findall(r"1+","".join("1" if a["val_dice"]==b["val_dice"] else "0" for a,b in zip(R[f"{m}_s{s}"]["hist"],R[f"{m}_s{s}"]["hist"][1:])))),default=0)) for s in seeds]
    T[m]=d
res["models"]=T; w=[m for m in W4 if m in T]
drop=np.mean([T[m]["0.5"]["far"]-T[m]["tau_w"]["far"] for m in w]); H={"C1":dict(drop=float(drop),holds=bool(drop>=.20))}
H["C2"]={m:{ds:dict(change=T[m]["change"][ds],holds=T[m]["change"][ds][1]>-.02) for ds in("busi_test","busbra")} for m in w}
H["C3"]={m:dict(freq=T[m]["freq_45_55"],holds=T[m]["freq_45_55"]<.30) for m in w}
if "ResUNet_BCEDice" in T: H["C4"]=dict(unweighted=T["ResUNet_BCEDice"]["0.5"]["far"],weighted=T["ResUNet"]["0.5"]["far"],holds=T["ResUNet_BCEDice"]["0.5"]["far"]<T["ResUNet"]["0.5"]["far"])
H["C5"]={m:{ds:(lambda c:dict(diff=c,holds=c[1]>0))(ci(dice("ResUNet",ds,0)-dice(m,ds,0))) for ds in("busi_test","busbra")} for m in("MATPUSeg","PUUNet") if m in T}
if "MATPUSeg" in T: H["C6"]=dict(composite=T["MATPUSeg"]["tau_w"]["far"],resunet=T["ResUNet"]["tau_w"]["far"],holds=T["MATPUSeg"]["tau_w"]["far"]>T["ResUNet"]["tau_w"]["far"])
res["hypotheses"]=H
for m in("PUUNet","MATPUSeg"):
    if m in T: q=np.array([x for s in seeds for x in R[f"{m}_s{s}"]["pu"]]); res["pu_"+m]=dict(sum_quantiles=np.percentile(q[:,0],[5,25,50,75,95]).tolist(),share_negative_sum=float((q[:,0]<0).mean()),norm_median=float(np.median(q[:,1])))
json.dump(res,open(out/"confirm_results.json","w"),indent=1)
for m in T: print(m,json.dumps({k:{a:round(b,3) for a,b in T[m][k].items() if not isinstance(b,list)} for k in("0.5","tau_w")}),"freq",round(T[m]["freq_45_55"],3),"\n   runs",T[m]["runs"])
print(json.dumps(H,indent=1))
