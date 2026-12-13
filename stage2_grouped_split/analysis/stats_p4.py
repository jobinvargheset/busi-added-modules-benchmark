"""Paper 4 pre-specified analysis of the grouped split (DESIGN_GROUPED.md, 'Analysis'). Reads results/colab_output only.
Exploratory extras are labelled 'exploratory' in the output."""
import json, pathlib
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr
R = pathlib.Path(__file__).resolve().parent.parent
RUNS = R / "results/colab_output/runs"; OUT = R / "results/statistics"; OUT.mkdir(parents=True, exist_ok=True)
BASE = ["PUUNet", "ResUNet", "UNet", "AttUNet", "UNetPP", "ResNet34UNet"]
ABL = ["MATPUSeg_noPU", "MATPUSeg_noDAG", "MATPUSeg_noTF", "MATPUSeg_noMCD", "MATPUSeg_BCEDice"]
ALL = ["MATPUSeg"] + BASE + ABL; SEEDS = [0, 1, 2]; B = 10_000
FILES = {"BUSI": "per_image_busi_test.csv", "BUSBRA": "per_image_busbra.csv"}

def load(m, s, ds): return pd.read_csv(RUNS / f"{m}_s{s}" / FILES[ds]).set_index("id")
D = {(m, s, d): load(m, s, d) for m in ALL for s in SEEDS for d in FILES}
for d in FILES:                                   # every run must hold the same images
    ref = D["MATPUSeg", 0, d]
    for m in ALL:
        for s in SEEDS:
            x = D[m, s, d]; assert x.index.is_unique and x.index.equals(ref.index) and (x.cls == ref.cls).all(), (m, s, d)

def score(m, d, col="dice", seeds=SEEDS):
    return pd.concat([D[m, s, d].loc[lambda t: t.cls != "normal", col] for s in seeds], axis=1).mean(axis=1)

def holm(p):
    p = np.asarray(p); o = np.argsort(p); a = np.empty(len(p)); run = 0
    for i, j in enumerate(o): run = max(run, min(1, (len(p) - i) * p[j])); a[j] = run
    return a

def boot(diff, seed=2026, groups=None):
    rng = np.random.default_rng(seed); v = diff.values
    if groups is None: m = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)])
    else:
        g = pd.DataFrame({"v": v, "g": np.asarray(groups)}).groupby("g").v.agg(["sum", "count"]).values
        m = np.empty(B)
        for b in range(B): t = g[rng.integers(0, len(g), len(g))].sum(0); m[b] = t[0] / t[1]
    return np.percentile(m, [2.5, 97.5])

def family(others, d, col="dice", seeds_for=None, groups=None):
    ref = score("MATPUSeg", d, col); rows = []
    for m in others:
        x = score(m, d, col, (seeds_for or {}).get(m, SEEDS)); df = ref - x
        lo, hi = boot(df, groups=groups); w = wilcoxon(ref, x)
        rows.append(dict(dataset=d, metric=col, vs=m, n=len(df), matpuseg=ref.mean(), other=x.mean(), diff=df.mean(), ci_lo=lo, ci_hi=hi,
                         median_diff=df.median(), W=w.statistic, p=w.pvalue))
    t = pd.DataFrame(rows); t["p_holm"] = holm(t.p)
    sig = (t.p_holm < .05) & ((t.ci_lo > 0) | (t.ci_hi < 0))
    t["verdict"] = np.where(sig & (t["diff"] > 0), "MATPUSeg better", np.where(sig & (t["diff"] < 0), "MATPUSeg worse", "no difference shown"))
    return t

if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.float_format", lambda v: f"{v:.4g}")
    T = {"1_primary_BUSI": family(BASE, "BUSI"), "2_secondary_BUSBRA": family(BASE, "BUSBRA"), "3_ablation_BUSI": family(ABL, "BUSI"),
         "4_exploratory_ablation_BUSBRA": family(ABL, "BUSBRA")}
    rows = []                                     # planned secondary (c): PU-UNet vs its matched ResUNet, Holm over 2
    for d in FILES:
        a, b = score("PUUNet", d), score("ResUNet", d); lo, hi = boot(a - b); w = wilcoxon(a, b)
        rows.append(dict(dataset=d, metric="dice", vs="ResUNet", n=len(a), puunet=a.mean(), other=b.mean(), diff=(a - b).mean(), ci_lo=lo, ci_hi=hi, median_diff=(a - b).median(), W=w.statistic, p=w.pvalue))
    t = pd.DataFrame(rows); t["p_holm"] = holm(t.p); T["5_secondary_PUUNet_vs_ResUNet"] = t
    pat = score("MATPUSeg", "BUSBRA").index.str.extract(r"(bus_\d+)")[0].values
    print("BUS-BRA patients (from file names):", len(set(pat)))
    T["6_exploratory_BUSBRA_patient_bootstrap"] = family(BASE, "BUSBRA", groups=pat)
    for k, t in T.items(): print("\n##", k); print(t.drop(columns=["dataset", "metric", "W"]).to_string(index=False)); t.to_csv(OUT / f"{k}.csv", index=False)
    r = pd.read_csv(R / "results/colab_output/runs_partAB.csv"); g = r.groupby("model")
    cols = [c for c in r.columns if c.startswith(("busi_test.", "busbra.")) and not c.endswith(".n")]
    ms = pd.DataFrame({c: g[c].mean().map("{:.3f}".format) + " ± " + g[c].std(ddof=1).map("{:.3f}".format) for c in cols}).loc[ALL]
    for c in ["params_M", "latency_ms_single", "latency_ms_inference", "epochs_run"]: ms[c] = g[c].mean().round(2)
    ms.to_csv(OUT / "7_mean_sd_over_seeds.csv", encoding="utf-8-sig"); print("\n## seeds mean ± SD"); print(ms.T.to_string())
    u = []                                        # uncertainty: the design's whole-image entropy and the code's lesion-area entropy
    for m in ALL:
        for s in SEEDS:
            for d in FILES:
                x = D[m, s, d]; x = x[x.cls != "normal"]
                if "mean_entropy" in x: u.append(dict(model=m, seed=s, dataset=d, rho_mean_entropy=spearmanr(x.mean_entropy, 1 - x.dice)[0], rho_lesion_entropy=spearmanr(x.lesion_entropy, 1 - x.dice, nan_policy="omit")[0]))
    u = pd.DataFrame(u); u.to_csv(OUT / "8_uncertainty.csv", index=False); print("\n## uncertainty"); print(u.groupby(["dataset", "model"])[["rho_mean_entropy", "rho_lesion_entropy"]].agg(["mean", "min", "max"]).to_string())
    f = []                                        # exploratory: false alarms on normal images at several area thresholds
    for m in ALL:
        x = pd.concat([D[m, s, "BUSI"].query("cls=='normal'") for s in SEEDS])
        f.append(dict(model=m, n_normal=len(x) // 3, median_px=x.pred_px.median(), **{f"fp>{t}px": (x.pred_px > t).mean() for t in (0, 50, 100, 500)}))
    f = pd.DataFrame(f); f.to_csv(OUT / "9_exploratory_normal_false_alarms.csv", index=False); print("\n## normal images"); print(f.to_string(index=False))
