"""Independent re-computation (no pandas, own signed-rank test and Holm, other bootstrap seed) against stats_p4.py output."""
import csv, json, math, pathlib, random
import numpy as np
R = pathlib.Path(__file__).resolve().parent.parent; RUNS = R / "results/colab_output/runs"; OUT = R / "results/statistics"
def rows(p): return list(csv.DictReader(open(p, encoding="utf-8-sig")))
def run(m, s, f): return {r["id"]: float(r["dice"]) for r in rows(RUNS / f"{m}_s{s}" / f) if r["cls"] != "normal"}
def sr(d):
    d = [x for x in d if x != 0]; n = len(d); o = sorted(range(n), key=lambda i: abs(d[i])); rk = [0] * n; i = 0; tie = 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[o[j + 1]]) == abs(d[o[i]]): j += 1
        for k in range(i, j + 1): rk[o[k]] = (i + j) / 2 + 1
        t = j - i + 1; tie += t ** 3 - t; i = j + 1
    wp = sum(r for r, x in zip(rk, d) if x > 0); mu = n * (n + 1) / 4; sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24 - tie / 48)
    return math.erfc(abs(wp - mu) / sd / math.sqrt(2))
bad = 0; chk = 0
for k, f in [("1_primary_BUSI", "per_image_busi_test.csv"), ("2_secondary_BUSBRA", "per_image_busbra.csv"), ("3_ablation_BUSI", "per_image_busi_test.csv")]:
    res = {}
    for r in rows(OUT / f"{k}.csv"):
        A = [run("MATPUSeg", s, f) for s in range(3)]; C = [run(r["vs"], s, f) for s in range(3)]
        d = np.array([sum(a[i] for a in A) / 3 - sum(c[i] for c in C) / 3 for i in A[0]])
        rng = np.random.default_rng(7); bs = d[rng.integers(0, len(d), (4000, len(d)))].mean(1) if len(d) < 500 else np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)])
        res[r["vs"]] = (d.mean(), sr(d), np.percentile(bs, [2.5, 97.5]), r)
    ps = sorted(res, key=lambda m: res[m][1]); run_max = 0
    for i, m in enumerate(ps):
        mean, p, ci, r = res[m]; run_max = max(run_max, min(1, (len(ps) - i) * p)); chk += 1
        ok = abs(mean - float(r["diff"])) < 1e-9 and (abs(math.log(max(p, 1e-300) / float(r["p"]))) < .02) and abs(ci[0] - float(r["ci_lo"])) < .003 and abs(ci[1] - float(r["ci_hi"])) < .003 and ((run_max < .05) == (float(r["p_holm"]) < .05))
        bad += not ok; print(k, m, round(mean, 5), f"p={p:.3g} (table {float(r['p']):.3g}) holm={run_max:.3g}", ci.round(4), "OK" if ok else "MISMATCH")
n = 0
for j in RUNS.glob("*/summary.json"):                     # per-image files must reproduce each run's logged mean Dice
    s = json.load(open(j)); m, sd = j.parent.name.rsplit("_s", 1)
    for d, f in [("busi_test", "per_image_busi_test.csv"), ("busbra", "per_image_busbra.csv")]:
        v = list(run(m, sd, f).values()); t = s[d]["dice_lesion"] if isinstance(s.get(d), dict) else s[f"{d}.dice_lesion"]
        n += 1; bad += abs(sum(v) / len(v) - t) > 1e-6
print(f"{chk} comparisons and {n} run means checked, {bad} mismatches")
