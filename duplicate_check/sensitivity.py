"""Planned in DESIGN_DUPLICATES.md: primary BUSI comparison and false-alarm rate without affected test images."""
import sys, pathlib, numpy as np, pandas as pd
H = pathlib.Path(__file__).parent; sys.path.insert(0, str(H.parent / "analysis")); import stats_p4 as S
from scipy.stats import wilcoxon
pd.set_option("display.width", 220, "display.max_columns", 30)
v = pd.read_csv(H / "verdicts.csv"); same = set(v[v.verdict == "same frame"].test_id); wide = same | set(v[v.verdict == "possibly same patient"].test_id)
tr = set(v[(v.verdict == "same frame") & (v.other_split == "train")].test_id)
t = S.D["MATPUSeg", 0, "BUSI"].cls
for n, s in (("same frame", same), ("of which in training", tr), ("wide", wide)): print(n, len(s), t[t.index.isin(s)].value_counts().to_dict())
orig = dict(S.D); out, fa = [], []
for name, drop in (("all", set()), ("no same-frame", same), ("no same-frame or same-patient", wide)):
    for k, x in orig.items(): S.D[k] = x[~x.index.isin(drop)] if k[2] == "BUSI" else x
    a = S.family(S.BASE, "BUSI"); a.insert(0, "set", name); a.insert(1, "family", "primary"); out.append(a)
    b = S.family(S.ABL, "BUSI"); b.insert(0, "set", name); b.insert(1, "family", "ablation"); out.append(b)
    r, p = S.score("ResUNet", "BUSI"), S.score("PUUNet", "BUSI"); lo, hi = S.boot(p - r); print(name, f"PU-UNet - ResUNet {(p-r).mean():.4f} [{lo:.4f}, {hi:.4f}] n={len(r)}")
    for m in S.ALL:
        z = [S.D[m, s, "BUSI"].query("cls=='normal'").pred_px.gt(0).mean() for s in S.SEEDS]
        fa.append(dict(set=name, model=m, n_normal=int((S.D[m, 0, "BUSI"].cls == "normal").sum()), dice=S.score(m, "BUSI").mean(), false_alarm=np.mean(z)))
    if name == "all": w = a.copy()
S.D.update(orig)
out = pd.concat(out); fa = pd.DataFrame(fa); out.to_csv(H / "sensitivity_comparisons.csv", index=False); fa.to_csv(H / "sensitivity_models.csv", index=False)
ref = pd.read_csv(S.OUT / "1_primary_BUSI.csv"); assert np.allclose(w["diff"], ref["diff"]) and np.allclose(w.p_holm, ref.p_holm); print("reproduces the published primary table")
print(out[["set","family","vs","n","matpuseg","other","diff","ci_lo","ci_hi","p_holm","verdict"]].round(4).to_string(index=False)); print(fa.pivot(index="model", columns="set", values=["dice","false_alarm"]).round(3).to_string())
g = []
for m in S.ALL:
    x = S.score(m, "BUSI"); i = x.index.isin(same); g.append(dict(model=m, affected=x[i].mean(), clean=x[~i].mean(), gap=x[i].mean() - x[~i].mean()))
g = pd.DataFrame(g); g.to_csv(H / "affected_vs_clean.csv", index=False); print(g.round(3).to_string(index=False))
d = v[(v.verdict == "same frame") & ~v.test_id.str.startswith("normal")].mask_dice; print("mask Dice same-frame lesion pairs", len(d), d.describe().round(3).to_dict(), "below .5:", (d < .5).sum())
f = pd.read_csv(H / "colab_output/pairs_flagged_all.csv"); f["c"] = f.id_a.str.split("/").str[0] + "-" + f.id_b.str.split("/").str[0]; print("all flagged by class", f.c.value_counts().to_dict())
q = f[(f.split_a == "test") & (f.split_b == "test")]; print("test-test flagged", len(q)); print(q[["id_a","id_b","ratio"]].to_string()); c = f[f.c.isin(["benign-malignant","malignant-normal","benign-normal"])]; print(c[["id_a","split_a","id_b","split_b","whole","shift"]].to_string())
