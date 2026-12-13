"""matpuseg_grouped_colab.ipynb -> confirm_colab.ipynb (PLAN_THEORY.md, Amendment 1). Every change to the stage-2 code is listed here."""
import json,pathlib,re
H=pathlib.Path(__file__).resolve().parent; nb=json.load(open(H.parent/"rerun_grouped/matpuseg_grouped_colab.ipynb",encoding="utf8"))
C=["".join(c["source"]) for c in nb["cells"]]
def rep(i,a,b):
    assert C[i].count(a)==1,(i,C[i].count(a),a); C[i]=C[i].replace(a,b)
C[0]="# Paper 4: confirmatory runs with new seeds (3, 4, 5)\nPlan: PLAN_THEORY.md, Amendment 1, written before these runs. Runtime > T4 GPU, then Run all. No Google Drive access is needed; results are printed in the last cell and kept in the notebook."
# 1. no Google Drive; runtime disk only
rep(1,'    from google.colab import drive\n    drive.mount("/content/drive")\n','')
rep(1,'DRIVE_DIR = "/content/drive/MyDrive/Paper4_MATPUSeg"   # results and checkpoints are kept here','DRIVE_DIR = "/content/p4"   # runtime disk')
rep(1,'os.path.join(DRIVE_DIR, "output_grouped")','os.path.join(DRIVE_DIR, "output_confirm")')
rep(1,'PART = "AB"     # "AB": main comparison (A) then ablations (B). "A" or "B" runs one part only.','PART = "C"')
# 2. new seeds and configurations; the last one uses the unweighted loss
rep(2,'PART = "A"          # "A": 7 models x 3 seeds.  "B": 5 ablation variants x 3 seeds.','PART = "C"\nDONE = set(os.environ.get("P4_DONE", "").split(",")) if "os" in globals() else set()   # runs finished in an earlier session')
rep(2,'seeds=[0, 1, 2]','seeds=[3, 4, 5]')
rep(7,'"MATPUSeg_BCEDice": lambda: MATPUSeg(img=S)}','"MATPUSeg_BCEDice": lambda: MATPUSeg(img=S), "ResUNet_BCEDice": lambda: _NotebookUNet(pu=False)}')
rep(7,'PARTS = {','PARTS = {"C": ["ResUNet", "MATPUSeg", "ResUNet_BCEDice", "PUUNet", "ResNet34UNet"],\n         ')
rep(9,'if name == "MATPUSeg_BCEDice" else aftl','if name.endswith("_BCEDice") else aftl')
# 3. record the gradient scaler (no effect on training)
rep(9,'sec=time.time() - t, nonfinite=nonfinite))','sec=time.time() - t, nonfinite=nonfinite, scale=float(scaler.get_scale()) if AMP else 1.0))')
# 4. evaluation: counts at 0.5 and tau_w, output bins; printed as compressed text
a=C[9].index("    _, vlog, _ = predict(model, busi_x[va], mc)"); b=C[9].index("def ",a) if "def " in C[9][a:] else len(C[9])
C[9]=C[9][:a]+'''    rec = confirm_eval(model, mc); rec.update(run=rid, model=name, seed=seed, best_epoch=best_ep, epochs_run=len(hist), best_val_dice=best, hist=hist)
    rec["pu"] = [[float(m.conv.weight[i].sum()), float(m.conv.weight[i].norm())] for m in model.modules() if isinstance(m, StableConvPU) for i in range(m.conv.weight.shape[0])]
    json.dump(rec, open(sj, "w"), default=float); emit(rid, rec)
    for f in ("best.pt", "last.pt"):
        if os.path.exists(os.path.join(rdir, f)): os.remove(os.path.join(rdir, f))

TAU_W = POS_W / (1 + POS_W)
def confirm_eval(model, mc):
    r = dict(pos_w=POS_W, tau_w=TAU_W, thr=[0.5, TAU_W])
    for tag, ids, x, y in [("val", busi_df.iloc[va].id, busi_x[va], busi_y[va]), ("busi_test", busi_df.iloc[te].id, busi_x[te], busi_y[te]), ("busbra", ext_df.id, ext_x, ext_y)]:
        pr, _, _ = predict(model, x, mc); g = y.astype(bool); G = g.sum((1, 2)); rows = [G.tolist()]
        for t in r["thr"]:
            p = pr >= t; rows += [p.sum((1, 2)).tolist(), (p & g).sum((1, 2)).tolist()]      # predicted pixels, true positives
        b = np.clip((pr * 100).astype(int), 0, 99)
        r[tag] = dict(ids=list(ids), G_P5_TP5_Pw_TPw=rows, bin_n=np.bincount(b.ravel(), minlength=100).tolist(), bin_pos=np.bincount(b[g], minlength=100).tolist(),
                      soft=[float((pr * g).sum()), float(pr.sum())])
    return r

def emit(rid, rec):
    import base64, zlib
    s = base64.b85encode(zlib.compress(json.dumps(rec, default=float).encode(), 9)).decode()
    k = [s[i:i + 4000] for i in range(0, len(s), 4000)]
    for i, c in enumerate(k): print(f"@@{rid} {i+1}/{len(k)} {c}", flush=True)
    d = rec["busi_test"]; G, P, T, Pw, Tw = map(np.array, d["G_P5_TP5_Pw_TPw"]); L = G > 0
    log(rid, "Dice", round(float((2*T[L]/(P[L]+G[L])).mean()), 4), "at tau", round(float((2*Tw[L]/(Pw[L]+G[L])).mean()), 4), "| FAR", round(float((P[~L] > 0).mean()), 3), "at tau", round(float((Pw[~L] > 0).mean()), 3))
'''
rep(11,'    if True:\n','    if f"{name}_s{seed}" not in DONE:\n')
nb["cells"]=nb["cells"][:12]
for c,s in zip(nb["cells"],C): c["source"]=s
json.dump(nb,open(H/"confirm_colab.ipynb","w",encoding="utf8"),indent=1)
