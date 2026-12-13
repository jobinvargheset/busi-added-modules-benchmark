"""Made-up speckle images with planted copies; runs the notebook's own cells."""
import json, os, sys, shutil, zipfile, pathlib, numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter as g
from PIL import Image, ImageDraw
T = pathlib.Path(sys.argv[1]); shutil.rmtree(T, ignore_errors=True); rng = np.random.default_rng(1)
def us(w, h):
    sp = g(rng.rayleigh(1, (h, w)), (1.0, 2.0)); sp = sp / sp.mean(); an = g(rng.normal(size=(h, w)), 30); an = an / an.std()
    y, x = np.mgrid[:h, :w]; les = ((x - w/2)/(w*.15))**2 + ((y - h/2)/(h*.12))**2 < 1
    a = 90 * sp**1.5 * np.exp(.3*an) * np.where(les, .3, 1) * (1.2 - .9*y/h); return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), les
R = T/"input/busi/Dataset_BUSI_with_GT"; rows = []; ims = {}
def put(i, im, split, les=None):
    p = R/i; p.parent.mkdir(parents=True, exist_ok=True); im.save(p); les = np.zeros((im.height, im.width), bool) if les is None else les
    Image.fromarray((les*255).astype(np.uint8)).save(str(p)[:-4] + "_mask.png"); rows.append(dict(id=i, cls=i.split("/")[0], split=split))
for k in range(1, 61):
    im, les = us(int(rng.integers(380, 760)), int(rng.integers(360, 600))); i = f"benign/benign ({k}).png"; ims[k] = im; put(i, im, "test" if k > 45 else "train", les)
def mark(im): im = im.copy(); d = ImageDraw.Draw(im); d.line((60, 80, 300, 220), fill=255, width=2); d.text((10, 10), "LT BREAST 3 CM", fill=255); return im
C = {"resized": lambda m: m.resize((int(m.width*.7), int(m.height*.8))), "crop": lambda m: m.crop((45, 30, m.width-60, m.height-50)), "mirror": lambda m: m.transpose(0),
     "bright": lambda m: m.point(lambda v: min(255, int(v*.6+30))), "marker": mark, "mirrorcrop": lambda m: m.transpose(0).crop((30, 20, m.width-40, m.height-30))}
for k, (n, f) in enumerate(C.items(), 1): put(f"malignant/malignant ({k}).png", f(ims[k]), "test" if k % 2 else "val")
(T/"drive/output").mkdir(parents=True); pd.DataFrame(rows).to_csv(T/"drive/output/split.csv", index=False); (T/"b").mkdir()
with zipfile.ZipFile(T/"drive/BUSBRA.zip", "w") as z:
    for k in range(40): us(400, 360)[0].save(T/"b/x.png"); z.write(T/"b/x.png", f"BUSBRA/Images/bus_{k:04d}-l.png")
os.environ.update(P4_DUP_TEST="1", P4_TEST_DRIVE=str(T/"drive"), P4_TEST_INPUT=str(T/"input"))
ns = {}
for c in json.load(open(pathlib.Path(__file__).with_name("duplicate_check_colab.ipynb"), encoding="utf8"))["cells"]:
    if c["cell_type"] == "code": exec(c["source"], ns)
f = pd.read_csv(T/"input/dupcheck/pairs_flagged_all.csv"); print(f.to_string())
want = {(f"benign/benign ({k}).png", f"malignant/malignant ({k}).png") for k in range(1, 7)}
got = {tuple(sorted(x)) for x in zip(f.id_a, f.id_b)}
print("planted found:", len(want & got), "of 6; false flags:", len(got - want)); print(dict(zip(range(1, 7), C)))
