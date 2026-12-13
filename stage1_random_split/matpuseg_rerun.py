# %% [markdown]
# # Paper 4 rerun: MATPUSeg vs baselines on BUSI, zero-shot on BUS-BRA
# Design fixed before any result: see DESIGN.md. Set PART below ("A" = main comparison, "B" = ablations), then Save & Run All.

# %%
PART = "A"          # "A": 7 models x 3 seeds.  "B": 5 ablation variants x 3 seeds.

import os, sys, shutil, time, json, glob, hashlib, math, random, zipfile, urllib.request, warnings
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from scipy import ndimage, stats
from sklearn.model_selection import train_test_split
warnings.filterwarnings("ignore", category=UserWarning)

SMOKE = os.environ.get("P4_SMOKE") == "1"           # local CPU test only
PART = os.environ.get("P4_PART", PART)
OUT = os.environ.get("P4_OUT", "/kaggle/working")
INPUT_ROOT = os.environ.get("P4_INPUT", "/kaggle/input")
os.makedirs(OUT, exist_ok=True)

CFG = dict(img=256, batch=8, epochs=100, warmup=10, patience=20, min_epochs=50, lr=1e-3, wd=1e-4, lr_min=1e-6,
           seeds=[0, 1, 2], split_seed=2026, mc_k=30, ds_weight=0.4, tv_alpha=0.7, ft_gamma=4/3,
           time_budget_h=11.0)
if SMOKE:
    CFG.update(img=64, epochs=3, warmup=1, patience=2, min_epochs=2, seeds=[0], mc_k=4, time_budget_h=1.0)
CFG["time_budget_h"] = float(os.environ.get("P4_BUDGET_H", CFG["time_budget_h"]))
CKPT_EVERY = int(os.environ.get("P4_CKPT_EVERY", "0"))   # Colab: save a resumable checkpoint every N epochs (0 = off, Kaggle)
TEST_STOP = os.environ.get("P4_TEST_STOP", "")          # smoke test only: "<run_id>:<epoch>" simulates a disconnect
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = DEV.type == "cuda"
NW = 0 if os.name == "nt" else 2          # DataLoader workers
T0 = time.time()
print("PART", PART, "| device", DEV, "| torch", torch.__version__, "| smoke", SMOKE)
if DEV.type == "cuda": print(torch.cuda.get_device_name(0))

def log(*a):
    msg = f"[{(time.time()-T0)/60:7.1f} min] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(os.path.join(OUT, f"log_part{PART}.txt"), "a") as f: f.write(msg + "\n")

# %% [markdown]
# ## Data: BUSI (train/val/test) and BUS-BRA (external, zero-shot)

# %%
def find_dir(root, name):
    for dp, dn, fn in os.walk(root):
        if os.path.basename(dp) == name: return dp
    return None

def load_gray(p, size, is_mask=False):
    im = Image.open(p).convert("L")
    im = im.resize((size, size), Image.NEAREST if is_mask else Image.BILINEAR)
    a = np.asarray(im)
    return (a > 127).astype(np.uint8) if is_mask else a.astype(np.uint8)

def load_busi(size):
    root = find_dir(INPUT_ROOT, "Dataset_BUSI_with_GT")
    assert root, "BUSI folder 'Dataset_BUSI_with_GT' not found: add the BUSI dataset as input"
    rows, imgs, msks, seen, dups = [], [], [], {}, []
    for cls in ["benign", "malignant", "normal"]:
        files = sorted(f for f in os.listdir(os.path.join(root, cls)) if f.endswith(".png") and "_mask" not in f)
        for f in files:
            stem = f[:-4]
            mfiles = sorted(glob.glob(os.path.join(root, cls, glob.escape(stem) + "_mask*.png")))
            if not mfiles: continue
            im = load_gray(os.path.join(root, cls, f), size)
            m = np.zeros((size, size), np.uint8)
            for mf in mfiles: m |= load_gray(mf, size, True)
            h = hashlib.md5(im.tobytes()).hexdigest()
            if h in seen: dups.append((f"{cls}/{f}", seen[h])); continue
            seen[h] = f"{cls}/{f}"
            rows.append(dict(id=f"{cls}/{f}", cls=cls, n_masks=len(mfiles), lesion_px=int(m.sum())))
            imgs.append(im); msks.append(m)
    df = pd.DataFrame(rows)
    return df, np.stack(imgs), np.stack(msks), dups

BUSBRA_URL = "https://zenodo.org/api/records/8231412/files/BUSBRA.zip/content"
def load_busbra(size):
    root = None
    for dp, dn, fn in os.walk(INPUT_ROOT):
        if any(f.startswith("mask_") and f.endswith(".png") for f in fn): root = os.path.dirname(dp); break
    if root is None:
        dest = os.path.join("/tmp" if not SMOKE else OUT, "busbra")
        if not os.path.isdir(dest):
            try:
                log("downloading BUS-BRA from Zenodo ...")
                zp = dest + ".zip"; urllib.request.urlretrieve(BUSBRA_URL, zp)
                with zipfile.ZipFile(zp) as z: z.extractall(dest)
                os.remove(zp)
            except Exception as e:
                log("BUS-BRA download failed:", repr(e)); return None, None, None
        root = dest
    import re
    key = lambda p: re.sub(r"(mask|bus)[_-]?", "", os.path.basename(p).lower())
    allp = glob.glob(os.path.join(root, "**", "*.png"), recursive=True)
    is_m = lambda p: "mask" in os.path.basename(p).lower() or "mask" in os.path.basename(os.path.dirname(p)).lower()
    ipaths = {key(p): p for p in allp if not is_m(p)}
    rows, imgs, msks = [], [], []
    for mp in sorted(p for p in allp if is_m(p)):
        k = key(mp)
        if k not in ipaths: continue
        imgs.append(load_gray(ipaths[k], size)); msks.append(load_gray(mp, size, True))
        rows.append(dict(id=os.path.basename(ipaths[k]), lesion_px=int(msks[-1].sum())))
    if not rows: log("BUS-BRA: no image/mask pairs found"); return None, None, None
    return pd.DataFrame(rows), np.stack(imgs), np.stack(msks)

S = CFG["img"]
busi_df, busi_x, busi_y, dups = load_busi(S)
log(f"BUSI: {len(busi_df)} images after removing {len(dups)} exact duplicates;", busi_df.cls.value_counts().to_dict())
idx = np.arange(len(busi_df))
tr, rest = train_test_split(idx, test_size=0.30, stratify=busi_df.cls, random_state=CFG["split_seed"])
va, te = train_test_split(rest, test_size=2/3, stratify=busi_df.cls.values[rest], random_state=CFG["split_seed"])
busi_df["split"] = ""
busi_df.loc[tr, "split"] = "train"; busi_df.loc[va, "split"] = "val"; busi_df.loc[te, "split"] = "test"
busi_df.to_csv(os.path.join(OUT, "split.csv"), index=False)
log("split sizes", busi_df.split.value_counts().to_dict())

ext_df, ext_x, ext_y = load_busbra(S)
log("BUS-BRA:", 0 if ext_df is None else len(ext_df), "images")

pos = busi_y[tr].mean(); POS_W = float(np.clip((1 - pos) / max(pos, 1e-6), 1, 20))
json.dump(dict(cfg=CFG, part=PART, busi_n=len(busi_df), busi_duplicates_removed=dups,
               busbra_n=0 if ext_df is None else len(ext_df), pos_weight=POS_W,
               device=str(DEV), gpu=torch.cuda.get_device_name(0) if DEV.type == "cuda" else None,
               torch=torch.__version__), open(os.path.join(OUT, f"data_info_part{PART}.json"), "w"), indent=1, default=str)
log(f"lesion pixel fraction (train) {pos:.4f} -> BCE pos_weight {POS_W:.2f}")

# %%
from torchvision.transforms import v2
from torchvision import tv_tensors
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

def fast_elastic(img, msk, alpha=1.0, sigma=10.0):
    """Same transform as torchvision v2.ElasticTransform(alpha, sigma): uniform(-1,1) noise, Gaussian blur
    (kernel 8*sigma+1, reflect), scaled by alpha/size, added to the identity grid (align_corners=False).
    The blur runs in scipy (about 5 ms) instead of torchvision's 81x81 CPU convolution (about 550 ms per image)."""
    H, W = img.shape[-2:]
    noise = torch.rand(2, H, W).numpy() * 2 - 1                    # torch RNG: distinct in every DataLoader worker
    d = np.stack([ndimage.gaussian_filter(noise[k], sigma, truncate=4.0, mode="reflect") for k in range(2)])
    d = torch.from_numpy(d).float(); d[0] *= alpha / W; d[1] *= alpha / H
    base = F.affine_grid(torch.eye(2, 3)[None], (1, 1, H, W), align_corners=False)
    grid = base + d.permute(1, 2, 0)[None]
    im = F.grid_sample(img[None].float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
    mk = F.grid_sample(msk[None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)[0]
    return im, mk

class SegDS(torch.utils.data.Dataset):
    def __init__(self, x, y, augment):
        self.x, self.y, self.augment = x, y, augment
        self.geo = v2.Compose([v2.RandomHorizontalFlip(0.5), v2.RandomVerticalFlip(0.5),
                               v2.RandomAffine(degrees=30, shear=10)])   # elastic (alpha 1, sigma 10) follows, see fast_elastic
        self.col = v2.ColorJitter(brightness=0.2, contrast=0.2)
    def __len__(self): return len(self.x)
    def __getitem__(self, i):
        img = torch.from_numpy(self.x[i]).float().div(255).unsqueeze(0)
        msk = tv_tensors.Mask(torch.from_numpy(self.y[i]).unsqueeze(0))
        if self.augment:
            img, msk = self.geo(tv_tensors.Image(img), msk)
            img, m2 = fast_elastic(img.as_subclass(torch.Tensor), msk.as_subclass(torch.Tensor))
            msk = tv_tensors.Mask(m2)
            img = self.col(tv_tensors.Image(img))
            img = (img + 0.02 * torch.randn_like(img)).clamp(0, 1)
        img = (img.as_subclass(torch.Tensor).repeat(3, 1, 1) - MEAN) / STD
        return img, msk.as_subclass(torch.Tensor).float()

# %% [markdown]
# ## Models

# %%
def gn(c): return nn.GroupNorm(8, c)

class StableConvPU(nn.Module):            # Eq. (1) of the draft; same code as the original notebook
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.theta_raw = nn.Parameter(torch.zeros(1)); self.eps = 1e-7; self.clip_val = 10.0
    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            theta = F.softplus(self.theta_raw) + self.eps
            L = self.conv(torch.log(F.softplus(x) + theta))
            return torch.exp(torch.clamp(L, -self.clip_val, self.clip_val))

class ProductUnitResBlock(nn.Module):     # original notebook
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False); self.gn1 = gn(cout); self.silu = nn.SiLU()
        self.conv_pu = StableConvPU(cout, cout); self.gn2 = gn(cout)
        self.shortcut = nn.Conv2d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
    def forward(self, x):
        h = self.silu(self.gn1(self.conv1(x)))
        return self.gn2(self.conv_pu(h)) + self.shortcut(x)

class ResBlock(nn.Module):                # original notebook
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False); self.gn1 = gn(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False); self.gn2 = gn(cout); self.silu = nn.SiLU()
        self.shortcut = nn.Conv2d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
    def forward(self, x):
        h = self.silu(self.gn1(self.conv1(x)))
        return self.silu(self.gn2(self.conv2(h)) + self.shortcut(x))

class _NotebookUNet(nn.Module):           # PUUNet / ResUNet of the original notebook
    def __init__(self, pu, w=32):
        super().__init__()
        B4 = ProductUnitResBlock if pu else ResBlock; B3 = ProductUnitResBlock if pu else ResBlock
        self.stem = nn.Sequential(nn.Conv2d(3, w, 3, padding=1, bias=False), gn(w), nn.SiLU())
        self.enc1, self.enc2, self.enc3 = ResBlock(w, w), ResBlock(w, 2*w), ResBlock(2*w, 4*w)
        self.enc4, self.bottleneck = B4(4*w, 8*w), B4(8*w, 16*w)
        self.pool = nn.MaxPool2d(2)
        self.up4, self.dec4 = nn.ConvTranspose2d(16*w, 8*w, 2, 2), B3(16*w, 8*w)
        self.up3, self.dec3 = nn.ConvTranspose2d(8*w, 4*w, 2, 2), B3(8*w, 4*w)
        self.up2, self.dec2 = nn.ConvTranspose2d(4*w, 2*w, 2, 2), ResBlock(4*w, 2*w)
        self.up1, self.dec1 = nn.ConvTranspose2d(2*w, w, 2, 2), ResBlock(2*w, w)
        self.head = nn.Conv2d(w, 1, 1)
    def forward(self, x):
        e1 = self.enc1(self.stem(x)); e2 = self.enc2(self.pool(e1)); e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3)); b = self.bottleneck(self.pool(e4))
        d = self.dec4(torch.cat([self.up4(b), e4], 1)); d = self.dec3(torch.cat([self.up3(d), e3], 1))
        d = self.dec2(torch.cat([self.up2(d), e2], 1)); d = self.dec1(torch.cat([self.up1(d), e1], 1))
        return {"out": self.head(d)}

def double_conv(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

class AttGate(nn.Module):                 # Oktay et al. 2018 additive attention gate
    def __init__(self, cg, cx, ci):
        super().__init__()
        self.wg = nn.Sequential(nn.Conv2d(cg, ci, 1), nn.BatchNorm2d(ci))
        self.wx = nn.Sequential(nn.Conv2d(cx, ci, 1), nn.BatchNorm2d(ci))
        self.psi = nn.Sequential(nn.Conv2d(ci, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())
    def forward(self, g, x): return x * self.psi(F.relu(self.wg(g) + self.wx(x)))

class UNet(nn.Module):                    # Ronneberger 2015 (+ optional attention gates, Oktay 2018)
    def __init__(self, w=32, attention=False):
        super().__init__()
        c = [w, 2*w, 4*w, 8*w, 16*w]
        self.enc = nn.ModuleList([double_conv(3, c[0])] + [double_conv(c[i], c[i+1]) for i in range(4)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[i+1], c[i], 2, 2) for i in reversed(range(4))])
        self.dec = nn.ModuleList([double_conv(2*c[i], c[i]) for i in reversed(range(4))])
        self.att = nn.ModuleList([AttGate(c[i], c[i], max(c[i]//2, 8)) for i in reversed(range(4))]) if attention else None
        self.pool = nn.MaxPool2d(2); self.head = nn.Conv2d(c[0], 1, 1)
    def forward(self, x):
        skips = []
        for i, blk in enumerate(self.enc):
            x = blk(x if i == 0 else self.pool(x)); skips.append(x)
        x = skips.pop()
        for j in range(4):
            u = self.up[j](x); s = skips.pop()
            if self.att is not None: s = self.att[j](u, s)
            x = self.dec[j](torch.cat([u, s], 1))
        return {"out": self.head(x)}

class UNetPP(nn.Module):                  # Zhou et al. 2018, no deep supervision
    def __init__(self, w=32):
        super().__init__()
        c = [w, 2*w, 4*w, 8*w, 16*w]; self.pool = nn.MaxPool2d(2)
        self.upf = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.X = nn.ModuleDict()
        for i in range(5): self.X[f"{i}_0"] = double_conv(3 if i == 0 else c[i-1], c[i])
        for j in range(1, 5):
            for i in range(0, 5 - j): self.X[f"{i}_{j}"] = double_conv(c[i]*j + c[i+1], c[i])
        self.head = nn.Conv2d(c[0], 1, 1)
    def forward(self, x):
        n = {}
        for i in range(5): n[(i, 0)] = self.X[f"{i}_0"](x if i == 0 else self.pool(n[(i-1, 0)]))
        for j in range(1, 5):
            for i in range(0, 5 - j):
                n[(i, j)] = self.X[f"{i}_{j}"](torch.cat([n[(i, k)] for k in range(j)] + [self.upf(n[(i+1, j-1)])], 1))
        return {"out": self.head(n[(0, 4)])}

class ResNet34UNet(nn.Module):            # ImageNet-pretrained encoder (torchvision)
    def __init__(self):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1)
        self.l0 = nn.Sequential(r.conv1, r.bn1, r.relu)               # /2, 64
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4   # /4 64, /8 128, /16 256, /32 512
        self.d4 = double_conv(512 + 256, 256); self.d3 = double_conv(256 + 128, 128)
        self.d2 = double_conv(128 + 64, 64); self.d1 = double_conv(64 + 64, 64); self.d0 = double_conv(64, 32)
        self.head = nn.Conv2d(32, 1, 1)
    def forward(self, x):
        up = lambda t: F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False)
        x0 = self.l0(x); x1 = self.l1(self.pool(x0)); x2 = self.l2(x1); x3 = self.l3(x2); x4 = self.l4(x3)
        d = self.d4(torch.cat([up(x4), x3], 1)); d = self.d3(torch.cat([up(d), x2], 1))
        d = self.d2(torch.cat([up(d), x1], 1)); d = self.d1(torch.cat([up(d), x0], 1))
        return {"out": self.head(self.d0(up(d)))}

# ---- MATPUSeg (draft Section 3.3) ----
class ConvResBlock(nn.Module):            # SPU-ResBlock with an ordinary conv in place of StableConvPU (ablation)
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False); self.gn1 = gn(cout); self.silu = nn.SiLU()
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False); self.gn2 = gn(cout)
        self.shortcut = nn.Conv2d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
    def forward(self, x):
        return self.gn2(self.conv2(self.silu(self.gn1(self.conv1(x))))) + self.shortcut(x)

class DualAttentionGate(nn.Module):       # SE channel attention (r=8) then spatial attention, conditioned on decoder signal g
    def __init__(self, cs, cg, r=8):
        super().__init__()
        self.gproj = nn.Conv2d(cg, cs, 1)
        self.fc = nn.Sequential(nn.Linear(cs, max(cs // r, 4)), nn.ReLU(inplace=True), nn.Linear(max(cs // r, 4), cs))
        self.sa = nn.Conv2d(3, 1, 7, padding=3)
    def forward(self, s, g):
        g = F.interpolate(self.gproj(g), size=s.shape[-2:], mode="bilinear", align_corners=False)
        a = torch.sigmoid(self.fc((s + g).mean((2, 3))))[:, :, None, None]
        sc = s * a
        m = torch.cat([sc.mean(1, keepdim=True), sc.amax(1, keepdim=True), g.mean(1, keepdim=True)], 1)
        return sc * torch.sigmoid(self.sa(m))

class TransformerBottleneck(nn.Module):
    def __init__(self, d=512, tokens=256, layers=2, heads=8, mlp=2.0, drop=0.1):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, tokens, d)); nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, int(d * mlp), drop, activation="gelu", batch_first=True, norm_first=False)
        self.enc = nn.TransformerEncoder(layer, layers)
    def forward(self, x):
        B, C, H, W = x.shape
        t = x.flatten(2).transpose(1, 2)
        pos = self.pos if self.pos.shape[1] == H * W else F.interpolate(
            self.pos.transpose(1, 2).reshape(1, C, int(self.pos.shape[1] ** .5), -1), size=(H, W), mode="bilinear").flatten(2).transpose(1, 2)
        return self.enc(t + pos).transpose(1, 2).reshape(B, C, H, W)

class MATPUSeg(nn.Module):
    def __init__(self, w=32, pu=True, dag=True, tf=True, mcd=True, img=256):
        super().__init__()
        Blk = ProductUnitResBlock if pu else ConvResBlock
        c = [w, 2*w, 4*w, 8*w, 16*w]                       # 32, 64, 128, 256 ; bottleneck 512
        self.stem = nn.Sequential(nn.Conv2d(3, c[0], 3, padding=1, bias=False), gn(c[0]), nn.SiLU())
        self.enc = nn.ModuleList([Blk(c[0], c[0]), Blk(c[0], c[1]), Blk(c[1], c[2]), Blk(c[2], c[3])])
        self.pool = nn.MaxPool2d(2)
        self.bott = Blk(c[3], c[4])
        self.tf = TransformerBottleneck(c[4], (img // 16) ** 2) if tf else nn.Identity()
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[i+1], c[i], 2, 2) for i in (3, 2, 1, 0)])
        self.dag = nn.ModuleList([DualAttentionGate(c[i], c[i+1]) for i in (3, 2, 1, 0)]) if dag else None
        self.dec = nn.ModuleList([Blk(2*c[i], c[i]) for i in (3, 2, 1, 0)])
        self.drop = nn.Dropout2d(0.3) if mcd else nn.Identity()
        self.mcd = mcd
        self.head = nn.Conv2d(c[0], 1, 1)
        self.aux = nn.ModuleList([nn.Conv2d(c[i], 1, 1) for i in (3, 2, 1)])   # deep supervision
    def forward(self, x):
        size = x.shape[-2:]; skips = []
        h = self.stem(x)
        for i, b in enumerate(self.enc):
            h = b(h if i == 0 else self.pool(h)); skips.append(h)
        h = self.tf(self.bott(self.pool(h)))
        aux = []
        for j in range(4):
            s = skips[3 - j]
            if self.dag is not None: s = self.dag[j](s, h)
            h = self.dec[j](torch.cat([self.up[j](h), s], 1))
            if j < 3: aux.append(F.interpolate(self.aux[j](h), size=size, mode="bilinear", align_corners=False))
        return {"out": self.head(self.drop(h)), "aux": aux}

def build(name):
    S = CFG["img"]
    return {"UNet": lambda: UNet(), "AttUNet": lambda: UNet(attention=True), "UNetPP": lambda: UNetPP(),
            "ResUNet": lambda: _NotebookUNet(pu=False), "PUUNet": lambda: _NotebookUNet(pu=True),
            "ResNet34UNet": lambda: ResNet34UNet(),
            "MATPUSeg": lambda: MATPUSeg(img=S),
            "MATPUSeg_noPU": lambda: MATPUSeg(pu=False, img=S), "MATPUSeg_noDAG": lambda: MATPUSeg(dag=False, img=S),
            "MATPUSeg_noTF": lambda: MATPUSeg(tf=False, img=S), "MATPUSeg_noMCD": lambda: MATPUSeg(mcd=False, img=S),
            "MATPUSeg_BCEDice": lambda: MATPUSeg(img=S)}[name]()

PARTS = {"A": ["MATPUSeg", "PUUNet", "ResUNet", "UNet", "AttUNet", "UNetPP", "ResNet34UNet"],
         "B": ["MATPUSeg_noPU", "MATPUSeg_noDAG", "MATPUSeg_noTF", "MATPUSeg_noMCD", "MATPUSeg_BCEDice"]}
MODELS = [m for p in PART for m in PARTS[p]]          # PART "A", "B" or "AB" (both, A first)
for m in MODELS:
    try: log(f"{m}: {sum(p.numel() for p in build(m).parameters())/1e6:.2f} M parameters")
    except Exception as e: log(f"{m}: cannot build ({e!r})")

# %% [markdown]
# ## Loss, metrics, training, evaluation

# %%
def aftl(logit, y):
    bce = F.binary_cross_entropy_with_logits(logit, y, pos_weight=torch.tensor(POS_W, device=logit.device))
    p = torch.sigmoid(logit)
    tp = (p * y).sum(); fn = ((1 - p) * y).sum(); fp = (p * (1 - y)).sum()
    ti = (tp + 1e-6) / (tp + CFG["tv_alpha"] * fn + (1 - CFG["tv_alpha"]) * fp + 1e-6)
    return bce + (1 - ti) ** (1 / CFG["ft_gamma"])

def bce_dice(logit, y):
    p = torch.sigmoid(logit)
    dice = (2 * (p * y).sum() + 1e-6) / (p.sum() + y.sum() + 1e-6)
    return F.binary_cross_entropy_with_logits(logit, y) + (1 - dice)

def total_loss(name, o, y):
    lf = bce_dice if name == "MATPUSeg_BCEDice" else aftl
    L = lf(o["out"].float(), y)
    if o.get("aux"): L = L + CFG["ds_weight"] * sum(lf(a.float(), y) for a in o["aux"]) / len(o["aux"])
    return L

def dice_np(p, g):
    sp, sg = p.sum(), g.sum()
    if sp == 0 and sg == 0: return 1.0
    return 2 * (p & g).sum() / (sp + sg)

def surface(m):
    return m & ~ndimage.binary_erosion(m, border_value=0)

def hd95(p, g):
    if g.sum() == 0: return np.nan
    if p.sum() == 0: return float(np.hypot(*p.shape))
    sp, sg = surface(p), surface(g)
    dg = ndimage.distance_transform_edt(~sg); dp = ndimage.distance_transform_edt(~sp)
    return float(np.percentile(np.concatenate([dg[sp], dp[sg]]), 95))

def img_metrics(prob, g):
    p = prob >= 0.5; g = g.astype(bool)
    tp = (p & g).sum(); fp = (p & ~g).sum(); fn = (~p & g).sum()
    return dict(dice=dice_np(p, g), iou=(tp / (tp + fp + fn)) if (tp + fp + fn) else 1.0,
                precision=tp / (tp + fp) if (tp + fp) else np.nan, recall=tp / (tp + fn) if (tp + fn) else np.nan,
                hd95=hd95(p, g), pred_px=int(p.sum()), any_pred=bool(p.any()))

def binned_auc_ap(prob, gt, bins=1000):
    b = np.clip((prob * bins).astype(int), 0, bins - 1)
    pos = np.bincount(b[gt], minlength=bins)[::-1].cumsum(); neg = np.bincount(b[~gt], minlength=bins)[::-1].cumsum()
    tpr = np.r_[0, pos / max(pos[-1], 1)]; fpr = np.r_[0, neg / max(neg[-1], 1)]
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    prec = pos / np.maximum(pos + neg, 1); rec = pos / max(pos[-1], 1)
    ap = float(np.sum(np.diff(np.r_[0, rec]) * prec))
    return auc, ap

def ece(prob, gt, bins=10):
    b = np.clip((prob * bins).astype(int), 0, bins - 1); e = 0.0; n = prob.size
    for k in range(bins):
        s = b == k
        if s.any(): e += s.sum() / n * abs(prob[s].mean() - gt[s].mean())
    return float(e)

def lr_at(ep):
    if ep < CFG["warmup"]: return CFG["lr"] * (ep + 1) / CFG["warmup"]
    t = (ep - CFG["warmup"]) / max(CFG["epochs"] - CFG["warmup"], 1)
    return CFG["lr_min"] + 0.5 * (CFG["lr"] - CFG["lr_min"]) * (1 + math.cos(math.pi * t))

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

@torch.no_grad()
def predict(model, x_np, mc):
    """Returns mean probability (N,H,W), mean logit used for temperature scaling, predictive entropy or None."""
    ds = SegDS(x_np, np.zeros_like(x_np), augment=False)
    dl = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=False, num_workers=NW)
    model.eval()
    if mc:
        for m in model.modules():
            if isinstance(m, (nn.Dropout2d, nn.Dropout)): m.train()
    K = CFG["mc_k"] if mc else 2
    probs = []
    for xb, _ in dl:
        xb = xb.to(DEV); acc = torch.zeros(xb.shape[0], 1, *xb.shape[-2:], device=DEV)
        for k in range(K):
            flip = (k % 2 == 1)
            xi = torch.flip(xb, [3]) if flip else xb
            with torch.autocast(device_type=DEV.type, enabled=AMP):
                o = model(xi)["out"].float()
            p = torch.sigmoid(o); acc += torch.flip(p, [3]) if flip else p
        probs.append((acc / K)[:, 0].cpu().numpy())
    pr = np.concatenate(probs).astype(np.float32)
    pc = np.clip(pr, 1e-6, 1 - 1e-6)
    ent = -(pc * np.log2(pc) + (1 - pc) * np.log2(1 - pc)) if mc else None
    return pr, np.log(pc / (1 - pc)), ent

def fit_temperature(logit, gt, n=2_000_000):
    rng = np.random.default_rng(0); flat = logit.ravel(); g = gt.ravel().astype(np.float32)
    sel = rng.choice(flat.size, min(n, flat.size), replace=False)
    z = torch.tensor(flat[sel]); y = torch.tensor(g[sel]); logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=100)
    def closure():
        opt.zero_grad(); l = F.binary_cross_entropy_with_logits(z / logT.exp(), y); l.backward(); return l
    opt.step(closure)
    return float(logT.exp())

def evaluate(name, model, mc, T):
    out = {}
    for tag, df, x, y in [("busi_test", busi_df.iloc[te].reset_index(drop=True), busi_x[te], busi_y[te]),
                          ("busbra", ext_df, ext_x, ext_y)]:
        if df is None: continue
        pr, lg, ent = predict(model, x, mc)
        rows = []
        for i in range(len(pr)):
            r = dict(id=df.iloc[i]["id"], cls=df.iloc[i].get("cls", "lesion"), **img_metrics(pr[i], y[i]))
            if ent is not None:
                wrong = (pr[i] >= 0.5) != y[i].astype(bool)
                r["mean_entropy"] = float(ent[i].mean())
                r["lesion_entropy"] = float(ent[i][(pr[i] >= 0.5) | y[i].astype(bool)].mean()) if ((pr[i] >= 0.5) | y[i].astype(bool)).any() else np.nan
                r["wrong_px"] = int(wrong.sum())
            rows.append(r)
        per = pd.DataFrame(rows); gt = y.astype(bool)
        auc, ap = binned_auc_ap(pr.ravel(), gt.ravel())
        pT = 1 / (1 + np.exp(-lg / T))
        s = dict(n=len(per), auc=auc, ap=ap, ece=ece(pr.ravel(), gt.ravel()), ece_T=ece(pT.ravel(), gt.ravel()))
        les = per[per.cls != "normal"]
        s.update(dice_lesion=float(les.dice.mean()), iou_lesion=float(les.iou.mean()), hd95_lesion=float(les.hd95.mean()),
                 precision_lesion=float(les.precision.mean()), recall_lesion=float(les.recall.mean()))
        if (per.cls == "normal").any(): s["normal_fp_rate"] = float(per[per.cls == "normal"].any_pred.mean())
        if ent is not None:
            s["spearman_entropy_vs_1mdice"] = float(stats.spearmanr(les.lesion_entropy, 1 - les.dice, nan_policy="omit")[0])
            wrong = (pr >= 0.5) != gt
            s["entropy_auroc_wrong_px"] = binned_auc_ap(np.clip(ent.ravel(), 0, 1), wrong.ravel())[0]
        out[tag] = (per, s, pr if tag == "busi_test" else None, ent if tag == "busi_test" else None)
    return out

def latency(model, mc):
    model.eval(); x = torch.randn(1, 3, CFG["img"], CFG["img"], device=DEV)
    with torch.no_grad():
        for _ in range(5): model(x)
        if DEV.type == "cuda": torch.cuda.synchronize()
        t = time.time(); reps = 20 if not SMOKE else 2
        for _ in range(reps): model(x)
        if DEV.type == "cuda": torch.cuda.synchronize()
    single = (time.time() - t) / reps * 1000
    return single, single * (CFG["mc_k"] if mc else 2)

def train_one(name, seed):
    rid = f"{name}_s{seed}"; rdir = os.path.join(OUT, "runs", rid)
    sj = os.path.join(rdir, "summary.json")
    if os.path.exists(sj):
        s0 = json.load(open(sj))
        if s0["epochs_run"] >= min(CFG["min_epochs"], CFG["epochs"]): log(rid, "already done"); return
        # amendment of 11 Dec 2026: early stopping only from epoch 50 on. A run that stopped earlier is redone;
        # the old one is kept, not deleted, in runs_superseded/.
        old = os.path.join(OUT, "runs_superseded", f"{rid}_stopped_after_{s0['epochs_run']}_epochs")
        os.makedirs(os.path.dirname(old), exist_ok=True); shutil.move(rdir, old)
        log(rid, f"redone: it stopped after {s0['epochs_run']} epochs, before min_epochs {CFG['min_epochs']} (old run moved to {old})")
    os.makedirs(rdir, exist_ok=True); set_seed(seed)
    try: model = build(name).to(DEV)
    except Exception as e: log(rid, "SKIPPED, cannot build:", repr(e)); return
    mc = isinstance(model, MATPUSeg) and model.mcd
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["wd"], betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    best, best_ep, hist, wait, start_ep = -1, -1, [], 0, 0
    ck = os.path.join(rdir, "last.pt")
    if CKPT_EVERY and os.path.exists(ck):                  # resume after a disconnect
        c = torch.load(ck, map_location=DEV, weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); scaler.load_state_dict(c["scaler"])
        best, best_ep, hist, wait, start_ep = c["best"], c["best_ep"], c["hist"], c["wait"], c["epoch"] + 1
        torch.save(c["best_model"], os.path.join(rdir, "best.pt"))   # best weights as of the checkpoint
        log(rid, f"resumed from checkpoint after epoch {c['epoch']} (best val Dice {best:.4f} at epoch {best_ep})")
    g = torch.Generator(); g.manual_seed(seed if start_ep == 0 else seed * 1000 + start_ep)   # uninterrupted run: as on Kaggle
    dl = torch.utils.data.DataLoader(SegDS(busi_x[tr], busi_y[tr], True), batch_size=CFG["batch"], shuffle=True,
                                     num_workers=NW, drop_last=True, generator=g, pin_memory=DEV.type == "cuda")
    stopped = start_ep >= CFG["min_epochs"] and wait >= CFG["patience"]
    for ep in range(start_ep, CFG["epochs"]):
        if stopped: break
        for gp in opt.param_groups: gp["lr"] = lr_at(ep)
        model.train(); t = time.time(); tl, nb, nonfinite = 0.0, 0, 0
        for xb, yb in dl:
            xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
            with torch.autocast(device_type=DEV.type, enabled=AMP):
                o = model(xb)
            L = total_loss(name, o, yb)
            if not torch.isfinite(L): nonfinite += 1; opt.zero_grad(); continue
            opt.zero_grad(set_to_none=True); scaler.scale(L).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); tl += L.item(); nb += 1
        pr, _, _ = predict(model, busi_x[va], mc=False)       # validation: deterministic, for speed
        vd = float(np.mean([dice_np(pr[i] >= 0.5, busi_y[va][i].astype(bool)) for i in range(len(pr))]))
        hist.append(dict(epoch=ep, lr=lr_at(ep), train_loss=tl / max(nb, 1), val_dice=vd, sec=time.time() - t, nonfinite=nonfinite))
        if ep < 3 or ep % 10 == 0: log(f"{rid} ep {ep} loss {tl/max(nb,1):.4f} val_dice {vd:.4f} {time.time()-t:.1f}s")
        if vd > best: best, best_ep, wait = vd, ep, 0; torch.save(model.state_dict(), os.path.join(rdir, "best.pt"))
        else:
            wait += 1
            if wait >= CFG["patience"] and ep + 1 >= CFG["min_epochs"]: stopped = True   # no early stop before min_epochs
        if CKPT_EVERY and ((ep + 1) % CKPT_EVERY == 0 or stopped or ep == CFG["epochs"] - 1):
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), best=best,
                            best_ep=best_ep, hist=hist, wait=wait, epoch=ep,
                            best_model=torch.load(os.path.join(rdir, "best.pt"), map_location="cpu")), ck + ".tmp")
            os.replace(ck + ".tmp", ck)
        if TEST_STOP == f"{rid}:{ep}": raise SystemExit(f"simulated disconnect after {rid} epoch {ep}")
        if stopped: break
    pd.DataFrame(hist).to_csv(os.path.join(rdir, "history.csv"), index=False)
    model.load_state_dict(torch.load(os.path.join(rdir, "best.pt"), map_location=DEV))
    _, vlog, _ = predict(model, busi_x[va], mc)
    T = fit_temperature(vlog, busi_y[va])
    res = evaluate(name, model, mc, T)
    lat1, latK = latency(model, mc)
    summ = dict(run=rid, model=name, seed=seed, best_epoch=best_ep, epochs_run=len(hist), best_val_dice=best,
                temperature=T, params_M=sum(p.numel() for p in model.parameters()) / 1e6,
                latency_ms_single=lat1, latency_ms_inference=latK, mc_dropout=mc,
                train_minutes=sum(h["sec"] for h in hist) / 60)
    for tag, (per, s, pr, ent) in res.items():
        per.to_csv(os.path.join(rdir, f"per_image_{tag}.csv"), index=False)
        summ[tag] = s
        if tag == "busi_test" and seed == CFG["seeds"][0]:
            np.savez_compressed(os.path.join(rdir, "examples_busi_test.npz"), ids=np.array(per.id), prob=pr.astype(np.float16),
                                entropy=None if ent is None else ent.astype(np.float16), image=busi_x[te], mask=busi_y[te])
    json.dump(summ, open(os.path.join(rdir, "summary.json"), "w"), indent=1, default=float)
    if seed != CFG["seeds"][0]: os.remove(os.path.join(rdir, "best.pt"))   # keep weights of seed 0 only (output size)
    if os.path.exists(ck): os.remove(ck)
    log(rid, "done:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summ.get("busi_test", {}).items()}))

# %% [markdown]
# ## Run

# %%
budget = CFG["time_budget_h"] * 3600
for seed, name in [(s, m) for p in PART for s in CFG["seeds"] for m in PARTS[p]]:
    if True:
        if time.time() - T0 > budget: log("time budget reached; not starting", name, seed); continue
        train_one(name, seed)
        if DEV.type == "cuda": torch.cuda.empty_cache()

# %% [markdown]
# ## Collect results of this part (full statistics are done afterwards, over both parts)

# %%
rows = []
for f in sorted(glob.glob(os.path.join(OUT, "runs", "*", "summary.json"))):
    s = json.load(open(f)); r = {k: v for k, v in s.items() if not isinstance(v, dict)}
    for tag in ("busi_test", "busbra"):
        for k, v in s.get(tag, {}).items(): r[f"{tag}.{k}"] = v
    rows.append(r)
tab = pd.DataFrame(rows); tab.to_csv(os.path.join(OUT, f"runs_part{PART}.csv"), index=False)
if len(tab):
    cols = [c for c in ["busi_test.dice_lesion", "busi_test.hd95_lesion", "busi_test.normal_fp_rate", "busbra.dice_lesion", "params_M"] if c in tab]
    print(tab.groupby("model")[cols].agg(["mean", "std"]).round(4).to_string())
log("finished part", PART)
