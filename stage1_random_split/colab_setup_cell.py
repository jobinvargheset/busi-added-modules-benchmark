# ===== Colab setup: run this cell first (then Runtime > Run all runs everything) =====
PART = "AB"     # "AB": main comparison (A) then ablations (B). "A" or "B" runs one part only.
DRIVE_DIR = "/content/drive/MyDrive/Paper4_MATPUSeg"   # results and checkpoints are kept here

import os, sys, glob, shutil, zipfile, subprocess, urllib.request
if os.environ.get("P4_COLAB_TEST") != "1":                  # (local test of this cell skips Drive and GPU)
    from google.colab import drive
    drive.mount("/content/drive")
    import torch
    assert torch.cuda.is_available(), "No GPU. Choose Runtime > Change runtime type > T4 GPU, then run again."
    print("GPU:", torch.cuda.get_device_name(0))
else:
    DRIVE_DIR = os.environ["P4_TEST_DRIVE"]
os.makedirs(DRIVE_DIR, exist_ok=True)
INP = os.environ.get("P4_TEST_INPUT", "/content/input"); os.makedirs(INP, exist_ok=True)

# --- BUSI: from MyDrive/Paper4_MATPUSeg/BUSI.zip if you put it there, otherwise from Kaggle (public, no login) ---
if not glob.glob(os.path.join(INP, "**", "Dataset_BUSI_with_GT"), recursive=True):
    zp = os.path.join(DRIVE_DIR, "BUSI.zip")
    if os.path.exists(zp):
        print("BUSI: unzipping", zp); zipfile.ZipFile(zp).extractall(os.path.join(INP, "busi"))
    else:
        try:
            try: import kagglehub
            except ImportError:
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kagglehub"], check=True); import kagglehub
            path = kagglehub.dataset_download("aryashah2k/breast-ultrasound-images-dataset")
            shutil.copytree(path, os.path.join(INP, "busi"), dirs_exist_ok=True)
        except Exception as e:
            raise SystemExit(f"BUSI download failed ({e!r}). Download the dataset zip from "
                             "kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset, put it in "
                             f"{DRIVE_DIR} as BUSI.zip, and run this cell again.")
assert glob.glob(os.path.join(INP, "**", "Dataset_BUSI_with_GT"), recursive=True), "BUSI folder not found"
print("BUSI ready")

# --- BUS-BRA (external test set, Zenodo, CC BY 4.0): downloaded once and kept on Drive ---
if not glob.glob(os.path.join(INP, "busbra", "**", "mask_*.png"), recursive=True):
    zp = os.path.join(DRIVE_DIR, "BUSBRA.zip")
    if not os.path.exists(zp):
        print("BUS-BRA: downloading 134 MB from Zenodo to", zp)
        urllib.request.urlretrieve("https://zenodo.org/api/records/8231412/files/BUSBRA.zip/content", zp + ".part")
        os.replace(zp + ".part", zp)
    zipfile.ZipFile(zp).extractall(os.path.join(INP, "busbra"))
print("BUS-BRA ready:", len(glob.glob(os.path.join(INP, "busbra", "**", "mask_*.png"), recursive=True)), "masks")

os.environ.update(P4_PART=PART, P4_OUT=os.path.join(DRIVE_DIR, "output"), P4_INPUT=INP,
                  P4_CKPT_EVERY="5",        # checkpoint every 5 epochs: after a disconnect, Run all continues from there
                  P4_BUDGET_H="1000")       # no time limit; Colab's own session limit is handled by resuming
print("Output folder:", os.environ["P4_OUT"])
