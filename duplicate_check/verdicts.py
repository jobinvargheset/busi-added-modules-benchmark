"""Visual verdicts on the 120 test-linked pairs (sheets T01-T12), recorded 12 Dec 2026 before any score was recomputed. Reviewer: Claude (AI); to be confirmed by the author."""
import pathlib, pandas as pd
H = pathlib.Path(__file__).parent
d = pd.read_csv(H / "colab_output/pairs_shown.csv"); d = d[d.pair.str[0] == "T"].copy()
VIEW = {58,62,65,67,68,70,73,74,75,76,77,78,80,81,89,93,116,117}     # other frame/view of the same scan or lesion
SAME = set(range(1, 73)) - VIEW                                       # T1-T72 except the above: same frame
n = d.pair.str[1:].astype(int)
d["verdict"] = ["same frame" if k in SAME else "possibly same patient" if k in VIEW else "different" for k in n]
d["note"] = n.map({54: "borderline: possibly neighbouring video frames", 56: "borderline: possibly neighbouring video frames"}).fillna("")
d["test_id"] = d.id_a.where(d.split_a == "test", d.id_b); d["other_id"] = d.id_b.where(d.split_a == "test", d.id_a)
d["other_split"] = d.split_b.where(d.split_a == "test", d.split_a)
d[["pair","test_id","other_id","other_split","verdict","note","whole","shift","mask_dice"]].to_csv(H / "verdicts.csv", index=False)
print(d.verdict.value_counts())
