"""rerun/matpuseg_rerun.py + colab_setup_cell.py -> matpuseg_grouped_colab.ipynb. The original files are not changed; every change is listed here."""
import hashlib, json, pathlib, re, pandas as pd
H = pathlib.Path(__file__).resolve().parent; D = H.parent / "rerun"
src = (D / "matpuseg_rerun.py").read_text(encoding="utf8"); setup = (D / "colab_setup_cell.py").read_text(encoding="utf8").strip("\n")
def rep(s, a, b): assert s.count(a) == 1, (s.count(a), a); return s.replace(a, b)
src = rep(src, '''tr, rest = train_test_split(idx, test_size=0.30, stratify=busi_df.cls, random_state=CFG["split_seed"])
va, te = train_test_split(rest, test_size=2/3, stratify=busi_df.cls.values[rest], random_state=CFG["split_seed"])
busi_df["split"] = ""
busi_df.loc[tr, "split"] = "train"; busi_df.loc[va, "split"] = "val"; busi_df.loc[te, "split"] = "test"
''', '''# grouped split: repeated frames stay together (DESIGN_GROUPED.md); "unused" = further copies of validation/test frames
_g = pd.read_csv(os.environ["P4_SPLIT"]).set_index("id")
assert _g.index.is_unique and set(_g.index) == set(busi_df.id), "the BUSI images do not match split_grouped.csv"
busi_df["group"] = busi_df.id.map(_g.group); busi_df["split"] = busi_df.id.map(_g.split)
tr, va, te = (idx[(busi_df.split == s).values] for s in ("train", "val", "test"))
assert busi_df[busi_df.split != "unused"].groupby("group").split.nunique().max() == 1
''')
g = pd.read_csv(H / "split_grouped.csv"); csv = (H / "split_grouped.csv").read_text(encoding="utf8"); md5 = hashlib.md5(csv.encode()).hexdigest()
setup = rep(setup, 'os.environ.update(P4_PART=PART, P4_OUT=os.path.join(DRIVE_DIR, "output")', 'os.environ.update(P4_PART=PART, P4_OUT=os.path.join(DRIVE_DIR, "output_grouped")')
setup = rep(setup, 'print("Output folder:"', '''# --- the grouped split (579 groups of repeated frames; see DESIGN_GROUPED.md) ---
SPLIT_CSV = """\\
''' + csv + '''"""
import hashlib
assert hashlib.md5(SPLIT_CSV.encode()).hexdigest() == "''' + md5 + '''", "the split in this cell was changed"
if os.environ.get("P4_COLAB_TEST") != "1":
    with open("/content/split_grouped.csv", "w", newline="") as f: f.write(SPLIT_CSV)
    os.environ["P4_SPLIT"] = "/content/split_grouped.csv"
print("Output folder:"''')
cells = []
def add(kind, text):
    c = {"cell_type": kind, "metadata": {}, "id": f"c{len(cells)}", "source": text}
    if kind == "code": c.update(execution_count=None, outputs=[])
    cells.append(c)
for k, b in enumerate(re.split(r"^# %%", src, flags=re.M)[1:]):
    head, _, body = b.partition("\n")
    if k == 0:
        add("markdown", "# Paper 4 retraining: BUSI split with repeated frames kept together\nPlan: DESIGN_GROUPED.md, written before any training on this split. Results go to **MyDrive/Paper4_MATPUSeg/output_grouped**; the earlier results in `output` are not touched.\n\n1. Runtime > Change runtime type > **T4 GPU**.  2. Runtime > **Run all**, and allow Google Drive access.  3. After a disconnect, **Run all** again: it continues from the last checkpoint.\n\nThe main comparison (21 trainings) runs first, then the ablations (15).")
        add("code", setup)
    elif head.strip() == "[markdown]": add("markdown", "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.strip().splitlines()))
    else: add("code", body.strip("\n"))
json.dump({"nbformat": 4, "nbformat_minor": 5, "cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}}}, open(H / "matpuseg_grouped_colab.ipynb", "w", encoding="utf8"), indent=1)
print(len(cells), "cells, split md5", md5)
