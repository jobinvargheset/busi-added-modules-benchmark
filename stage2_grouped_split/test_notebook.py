"""Runs the notebook's own code cells on made-up data (CPU, tiny). argv: work folder, optional '<run>:<epoch>' simulated disconnect"""
import json, os, pathlib, sys, zipfile, numpy as np, pandas as pd
from PIL import Image
T = pathlib.Path(sys.argv[1]); rng = np.random.default_rng(0); (T / "drive").mkdir(parents=True, exist_ok=True)
if not (T / "split.csv").exists():
    rows = []; k = 0
    with zipfile.ZipFile(T / "drive/BUSI.zip", "w") as z:
        def put(a, n): Image.fromarray(a.astype(np.uint8)).save(T / "x.png"); z.write(T / "x.png", n)
        for c, n in (("benign", 24), ("malignant", 14), ("normal", 10)):
            for i in range(1, n + 1):
                a = rng.normal(110, 25, (90, 100)).clip(0, 255); m = np.zeros((90, 100))
                if c != "normal": y, x = rng.integers(15, 50, 2); m[y:y+20, x:x+26] = 255; a[m > 0] *= .4
                put(a, f"Dataset_BUSI_with_GT/{c}/{c} ({i}).png"); put(m, f"Dataset_BUSI_with_GT/{c}/{c} ({i})_mask.png")
                s = "train" if i <= n * .6 else "val" if i <= n * .75 else "test"; rows.append(dict(id=f"{c}/{c} ({i}).png", cls=c, group=k, split=s)); k += 1
    rows[-1].update(split="unused", group=rows[-2]["group"]); pd.DataFrame(rows).to_csv(T / "split.csv", index=False)
    with zipfile.ZipFile(T / "drive/BUSBRA.zip", "w") as z:
        for i in range(8):
            a = rng.normal(110, 25, (80, 90)).clip(0, 255); m = np.zeros((80, 90)); m[20:50, 25:60] = 255; a[m > 0] *= .4
            put(a, f"BUSBRA/Images/bus_{i:04d}-l.png"); put(m, f"BUSBRA/Masks/mask_{i:04d}-l.png")
os.environ.update(P4_COLAB_TEST="1", P4_SMOKE="1", P4_TEST_DRIVE=str(T / "drive"), P4_TEST_INPUT=str(T / "input"), P4_SPLIT=str(T / "split.csv"))
if len(sys.argv) > 2: os.environ["P4_TEST_STOP"] = sys.argv[2]
ns = {"__name__": "__main__"}
for c in json.load(open(pathlib.Path(__file__).with_name("matpuseg_grouped_colab.ipynb"), encoding="utf8"))["cells"]:
    if c["cell_type"] == "code":
        exec(compile(c["source"].replace('P4_CKPT_EVERY="5"', 'P4_CKPT_EVERY="1"'), c["id"], "exec"), ns)
sp = pd.read_csv(T / "split.csv"); want = set(sp[sp.split == "test"].id); R = T / "drive/output_grouped"
runs = sorted((R / "runs").glob("*/per_image_busi_test.csv"))
assert len(runs) == 12 and all(set(pd.read_csv(f).id) == want for f in runs)
d = ns["busi_df"]; assert set(d.id[ns["tr"]]) == set(sp[sp.split == "train"].id) and set(d.id[ns["va"]]) == set(sp[sp.split == "val"].id)
assert all(len(pd.read_csv(f)) == 8 for f in (R / "runs").glob("*/per_image_busbra.csv")) and not (T / "drive/output").exists()
print("TEST PASSED:", len(runs), "runs, test images", len(want), "| 'unused' image in no set:", sp[sp.split == "unused"].id.tolist())
