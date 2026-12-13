"""Grouped BUSI split. Groups = connected components of flagged pairs (rerun/duplicate_check). See DESIGN_GROUPED.md."""
import pathlib, collections, re, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
H = pathlib.Path(__file__).resolve().parent; D = H.parent / "rerun"
sp = pd.read_csv(D / "results/colab_output/split.csv"); f = pd.read_csv(D / "duplicate_check/colab_output/pairs_flagged_all.csv"); v = pd.read_csv(D / "duplicate_check/verdicts.csv")
diff = {frozenset(x) for x in v[v.verdict == "different"][["test_id", "other_id"]].values}
edges = [tuple(x) for x in f[["id_a", "id_b"]].values if frozenset(x) not in diff] + [tuple(x) for x in v[v.verdict != "different"][["test_id", "other_id"]].values]
par = {i: i for i in sp.id}
def find(x):
    while par[x] != x: x = par[x]
    return x
for a, b in edges: par[find(a)] = find(b)
key = lambda i: (i.split("/")[0], int(re.search(r"\((\d+)\)", i)[1]))
G = collections.defaultdict(list)
for i in sp.id: G[find(i)].append(i)
G = sorted((sorted(g, key=key) for g in G.values()), key=lambda g: key(g[0]))
cls = ["mixed" if len({i.split("/")[0] for i in g}) > 1 else g[0].split("/")[0] for g in G]
pure = [k for k, c in enumerate(cls) if c != "mixed"]; pc = [cls[k] for k in pure]
tr, rest = train_test_split(pure, test_size=0.30, stratify=pc, random_state=2026)
va, te = train_test_split(rest, test_size=2/3, stratify=[cls[k] for k in rest], random_state=2026)
S = {k: s for s, ks in (("train", tr), ("val", va), ("test", te)) for k in ks}
rows = []
for k, g in enumerate(G):
    s = S.get(k, "train")                                   # groups with mixed labels go to training
    rows += [dict(id=i, group=k, split=s if s == "train" or j == 0 else "unused") for j, i in enumerate(g)]
out = pd.DataFrame(rows); out["cls"] = out.id.str.split("/").str[0]
assert len(out) == 779 and out.id.is_unique
assert (out[out.split != "unused"].groupby("group").split.nunique() == 1).all()
sd = dict(zip(out.id, out.split)); bad = [(a, b) for a, b in edges if sd[a] != sd[b] and "unused" not in (sd[a], sd[b])]; assert not bad, bad
out[["id", "cls", "group", "split"]].to_csv(H / "split_grouped.csv", index=False, lineterminator="\n")
print(len(G), "groups,", cls.count("mixed"), "mixed"); print(pd.crosstab(out.split, out.cls, margins=True))
old = dict(zip(sp.id, sp.split)); print("new test images by old split:", collections.Counter(old[i] for i in out[out.split == "test"].id))
