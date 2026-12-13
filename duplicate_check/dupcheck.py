# %% [markdown]
# # Paper 4: near-duplicate check on BUSI
# No GPU and no training needed. Choose **Runtime > Run all** and allow Google Drive access.
# Output: **MyDrive/Paper4_MATPUSeg/output/dupcheck.zip**. The rules are in DESIGN_DUPLICATES.md.

# %%
import os, sys, glob, shutil, zipfile, subprocess, hashlib, json, time, urllib.request
import numpy as np, pandas as pd, scipy.fft as sf
from scipy.ndimage import gaussian_filter
from PIL import Image, ImageDraw, ImageFont

TEST = os.environ.get("P4_DUP_TEST") == "1"          # local test with made-up images
if TEST:
    DRIVE_DIR, INP = os.environ["P4_TEST_DRIVE"], os.environ["P4_TEST_INPUT"]
else:
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE_DIR, INP = "/content/drive/MyDrive/Paper4_MATPUSeg", "/content/input"
os.makedirs(INP, exist_ok=True)
has = lambda *p: glob.glob(os.path.join(INP, *p), recursive=True)
if not has("**", "Dataset_BUSI_with_GT"):
    zp = os.path.join(DRIVE_DIR, "BUSI.zip")
    if os.path.exists(zp): zipfile.ZipFile(zp).extractall(os.path.join(INP, "busi"))
    else:
        try: import kagglehub
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kagglehub"], check=True); import kagglehub
        shutil.copytree(kagglehub.dataset_download("aryashah2k/breast-ultrasound-images-dataset"), os.path.join(INP, "busi"), dirs_exist_ok=True)
if not has("busbra", "**", "bus_*.png"):
    zp = os.path.join(DRIVE_DIR, "BUSBRA.zip")
    if not os.path.exists(zp):
        zp = os.path.join(INP, "BUSBRA.zip"); print("Downloading BUS-BRA (134 MB) from Zenodo")
        urllib.request.urlretrieve("https://zenodo.org/api/records/8231412/files/BUSBRA.zip/content", zp)
    zipfile.ZipFile(zp).extractall(os.path.join(INP, "busbra"))
ROOT = has("**", "Dataset_BUSI_with_GT")[0]
BRA = sorted(has("busbra", "**", "bus_*.png")); assert BRA, "BUS-BRA images not found"

# the split used in the rerun; it must be the same one that the paper's results come from
sp = pd.read_csv(os.path.join(DRIVE_DIR, "output", "split.csv")).sort_values("id").reset_index(drop=True)
h = hashlib.md5(";".join(sorted(f"{a}|{b}" for a, b in zip(sp.id, sp.split))).encode()).hexdigest()
if not TEST: assert h == "d51f38da4481b5053651a2a3f7351b2d", "split.csv on Drive is not the split used in the paper"
paths = [os.path.join(ROOT, *i.split("/")) for i in sp.id]
missing = [p for p in paths if not os.path.exists(p)]; assert not missing, missing[:5]
N = len(sp); print("BUSI images:", N, sp.split.value_counts().to_dict(), "| BUS-BRA images:", len(BRA))

# %%
S, Q, PAD = 128, 4, 256      # whole-image size; shrink factor and frame for the shift/crop search
t0 = time.time()
def gray(p): return Image.open(p).convert("L")
def texture(a):
    """Fine texture with local contrast normalised, so brightness, contrast and large markers matter little."""
    a = np.asarray(a, np.float32); d = a - gaussian_filter(a, 2.0)
    d = np.clip(d / (np.sqrt(gaussian_filter(d * d, 6.0)) + 2.0), -3, 3); d -= d.mean()
    return d / (np.linalg.norm(d) + 1e-6)
def whole(im): return texture(im.resize((S, S), Image.BILINEAR))
def frame(im):
    t = texture(im.resize((max(8, im.width // Q), max(8, im.height // Q)), Image.BOX))[:PAD, :PAD]
    out = np.zeros((PAD, PAD), np.float32); out[:t.shape[0], :t.shape[1]] = t / (np.linalg.norm(t) + 1e-6); return out
def feats(ps):
    ims = [gray(p) for p in ps]; W = np.stack([whole(i) for i in ims]); F = np.stack([frame(i) for i in ims])
    f = lambda x: np.concatenate([sf.rfft2(x[k:k+64], workers=-1) for k in range(0, len(x), 64)]).astype(np.complex64)
    return W.reshape(len(ps), -1), W[:, :, ::-1].reshape(len(ps), -1), f(F), f(F[:, :, ::-1])
def peak(fa, FB):            # highest cross-correlation of one image with many
    return np.concatenate([sf.irfft2(FB[k:k+64] * np.conj(fa), s=(PAD, PAD), workers=-1).max((1, 2)) for k in range(0, len(FB), 64)])

W, Wm, F, Fm = feats(paths)
pick = np.random.default_rng(2026).choice(len(BRA), min(150, len(BRA)), replace=False)
bW, bWm, bF, bFm = feats([BRA[i] for i in sorted(pick)])
print(f"features ready, {time.time()-t0:.0f} s")

A, B = np.maximum(W @ W.T, W @ Wm.T), np.zeros((N, N), np.float32)
mir = np.zeros((N, N), bool); nullB = np.zeros((N, len(pick)), np.float32)
for i in range(N):
    if i + 1 < N:
        x, y = peak(F[i], F[i+1:]), peak(F[i], Fm[i+1:]); B[i, i+1:] = np.maximum(x, y)
        mir[i, i+1:] = np.maximum(W[i+1:] @ W[i], x) < np.maximum(Wm[i+1:] @ W[i], y)
    nullB[i] = np.maximum(peak(F[i], bF), peak(F[i], bFm))
    if i % 100 == 0: print(f"  {i}/{N}  {time.time()-t0:.0f} s", flush=True)
nullA = np.maximum(W @ bW.T, W @ bWm.T)
tA, tB = float(nullA.max()), float(nullB.max())
print(f"thresholds from {nullA.size} different-patient pairs: whole {tA:.3f}, shift/crop {tB:.3f}")

# %%
iu, ju = np.triu_indices(N, 1)
P = pd.DataFrame(dict(i=iu, j=ju, whole=A[iu, ju], shift=B[iu, ju], mirrored=mir[iu, ju]))
P["ratio"] = np.maximum(P.whole / tA, P["shift"] / tB); P["flagged"] = P.ratio > 1
for s, k in (("a", "i"), ("b", "j")):
    P[f"id_{s}"] = sp.id.values[P[k]]; P[f"split_{s}"] = sp.split.values[P[k]]
P["test_leak"] = (P.split_a == "test") ^ (P.split_b == "test")          # one image in test, the other in train or val
P = P.sort_values("ratio", ascending=False).reset_index(drop=True)

def mask(p, size=256):
    m = np.zeros((size, size), bool)
    for q in glob.glob(glob.escape(p[:-4]) + "_mask*.png"): m |= np.asarray(Image.open(q).convert("L").resize((size, size), Image.NEAREST)) > 127
    return m
def mdice(r):
    a, b = mask(paths[r.i]), mask(paths[r.j]); b = b[:, ::-1] if r.mirrored else b
    return 1.0 if a.sum() + b.sum() == 0 else 2 * (a & b).sum() / (a.sum() + b.sum())
OUT = os.path.join(INP, "dupcheck"); shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT)
def some(d, extra, cap): return d.head(min(cap, int(d.flagged.sum()) + extra))
leak, rest = some(P[P.test_leak], 40, 240), some(P[~P.test_leak], 10, 60)
shown = pd.concat([leak, rest]).copy(); shown["mask_dice"] = [mdice(r) for r in shown.itertuples()]
shown.insert(0, "pair", [f"T{k+1}" for k in range(len(leak))] + [f"R{k+1}" for k in range(len(rest))])
shown.drop(columns=["i", "j"]).round(4).to_csv(os.path.join(OUT, "pairs_shown.csv"), index=False)
P[P.flagged].drop(columns=["i", "j"]).round(4).to_csv(os.path.join(OUT, "pairs_flagged_all.csv"), index=False)

font = ImageFont.load_default(13); H, CW, PER = 230, 620, 10
for kind, d in (("T", shown[shown.pair.str[0] == "T"]), ("R", shown[shown.pair.str[0] == "R"])):
    for s in range(0, len(d), PER):
        sheet = Image.new("L", (2 * CW, (PER // 2) * (H + 36)), 255); dr = ImageDraw.Draw(sheet)
        for k, r in enumerate(d.iloc[s:s+PER].itertuples()):
            x0, y0 = (k % 2) * CW, (k // 2) * (H + 36)
            dr.text((x0 + 4, y0 + 1), f"{r.pair} {'FLAG' if r.flagged else 'below'} whole {r.whole/tA:.2f} shift {r.shift/tB:.2f}{' MIRROR' if r.mirrored else ''} maskDice {r.mask_dice:.2f}", 0, font)
            dr.text((x0 + 4, y0 + 16), f"{r.id_a} [{r.split_a}]   |   {r.id_b} [{r.split_b}]", 0, font)
            for q, z in enumerate((r.i, r.j)):
                im = gray(paths[z]); im.thumbnail((CW // 2 - 6, H)); sheet.paste(im, (x0 + q * CW // 2 + 2, y0 + 34))
        sheet.save(os.path.join(OUT, f"sheet_{kind}{s//PER+1:02d}.jpg"), quality=72)
info = dict(split_md5=h, n_busi=N, n_null_images=len(pick), n_null_pairs=int(nullA.size), threshold_whole=tA, threshold_shift=tB,
            flagged_pairs=int(P.flagged.sum()), flagged_pairs_test_vs_trainval=int((P.flagged & P.test_leak).sum()),
            test_images_in_those_pairs=int(pd.unique(pd.concat([P[P.flagged & P.test_leak & (P[f"split_{s}"] == "test")][f"id_{s}"] for s in "ab"])).size),
            shown_T=len(leak), shown_R=len(rest), seconds=round(time.time() - t0))
json.dump(info, open(os.path.join(OUT, "info.json"), "w"), indent=1)
z = shutil.make_archive(os.path.join(INP, "dupcheck"), "zip", OUT)
dst = os.path.join(DRIVE_DIR, "output", "dupcheck.zip"); shutil.copy(z, dst)
print(json.dumps(info, indent=1)); print(f"DONE. Saved {dst} ({os.path.getsize(dst)/1e6:.1f} MB)")
