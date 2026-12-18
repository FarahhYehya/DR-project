# %% [markdown]
# # B1 — Grading-only baseline (fixed): EfficientNet-B3 → DR grade 0–4
#
# **Phase II plan, row B1:** EfficientNet-B3 (ImageNet weights) + a grading head, trained for five-class ordinal DR grading only. It is the reference every multi-task model (M1–M3) has to beat.
#
# This is the corrected version of `B1_grading_baseline.ipynb` (see `B1_CHANGELOG.md`). Main differences: validated QWK / threshold code, finite-value checks, ordered CORAL cut-points, correct gradient accumulation, stricter leakage rules, versioned caches, a unique folder per experiment configuration, a preprocessing-QA section, conservative augmentation, and controlled data-source and class-imbalance experiments.
#
# | Stage | What happens | Output |
# |---|---|---|
# | 0 | Config + **self-tests** (synthetic data, no dataset needed) | test report |
# | 1 | Load FGADR + DDR, FOV-crop, resize once to 1024 px, cache with a **signature** | versioned cache (`cache_<version>_s1024.tar` on Drive) |
# | 2 | Leakage control (pHash + exact content hash + same-stem links) → **master split manifest**; DDR-only and DDR+FGADR cohorts with identical DDR val/test | `master_splits_<hash>.csv`, `cohort_<name>.csv` |
# | 3 | **Preprocessing QA**: FOV failures, before/after colour statistics, DDR vs FGADR domain checks, montages | `qa/` figures + tables |
# | 4 | Stage A — choose the grading loss (CE / Smooth-L1 / CORAL) on **validation** QWK | `winner.json` |
# | 5 | Stage B — 3 seeds of the winning loss | mean ± std |
# | 6 | Test results, Grad-CAM, TTA chosen on validation, comparison between experiments | `results/` |
#
# **One configuration per run of the notebook.** `TRAIN_SOURCES` and `IMBALANCE` define the experiment; every configuration gets its own folder (`experiments/<id>`), so results can never be mixed up. See "How to run the experiments" below.
#
# **Run order:** (1) `DRY_RUN = True` once (smoke test) → (2) `DRY_RUN = False`, check sections 1–3 before training → (3) the experiments.

# %% [markdown]
# ## How to run the experiments
#
# | Experiment | Settings | Notes |
# |---|---|---|
# | Smoke test | `DRY_RUN=True` | tiny subset, 256 px, 1 epoch; never report these numbers |
# | **Stage A** (pick the loss) | `TRAIN_SOURCES=["DDR","FGADR"]`, `IMBALANCE="weights"`, `RUN_STAGE_A=True` | winner chosen on validation only |
# | **Exp 1a** B1-DDR+FGADR | `TRAIN_SOURCES=["DDR","FGADR"]`, `RUN_STAGE_A=False`, `FORCE_LOSS=<winner>` | 3 seeds |
# | **Exp 1b** B1-DDR | `TRAIN_SOURCES=["DDR"]`, `RUN_STAGE_A=False`, `FORCE_LOSS=<winner>` | same DDR val/test (checked automatically) |
# | **Exp 2** imbalance | on one cohort: `IMBALANCE="weights"` / `"sampler"` / `"none"` (one run each) | never weights + sampler together |
# | Final numbers | `PROFILE="full"` (1024 px) — or `"fallback768"` for **every** model if 1024 does not fit | never compare models trained at different resolutions |
#
# `PROFILE="fast"` (512 px) is for debugging and early screening only. After two experiments have finished, set `COMPARE_WITH` (section 9) to compare them on the same test images with a paired bootstrap.

# %% [markdown]
# ## 0. Setup

# %%
import subprocess, sys
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm", "huggingface_hub"], check=False)

import os, re, json, math, time, copy, pickle, random, shutil, tarfile, hashlib, warnings
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np, pandas as pd, cv2
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import cohen_kappa_score, f1_score, confusion_matrix, roc_auc_score, recall_score, roc_curve

import torch, torch.nn as nn, torch.nn.functional as F
import timm

warnings.filterwarnings("ignore")
cv2.setNumThreads(1)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("torch", torch.__version__, "| timm", timm.__version__, "| device:", DEVICE,
      "|", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "NO GPU (Runtime > Change runtime type > T4 GPU)")
if DEVICE == "cuda":
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# %%
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")      # FGADR shortcut + checkpoints/results on your Drive

# %% [markdown]
# ## 0.1 Configuration
# Everything you may want to change is in this one cell. Settings below the "same for all models" line must be identical for B1, B2 and M1–M4.

# %%
# ================================ CONFIG ================================
PROFILE       = "fast"      # "fast": 512 px (debugging) | "full": 1024 px (final) | "fallback768": 768 px (if 1024 does not fit, for ALL models)
DRY_RUN       = False       # True: tiny subset, 256 px, 1 epoch -> checks the whole pipeline quickly
TRAIN_SOURCES = ["DDR", "FGADR"]   # the training cohort: ["DDR"] or ["DDR", "FGADR"]. Val/test are always the same DDR images.
IMBALANCE     = "weights"   # "weights" (class-weighted loss) | "sampler" (balanced sampling, unweighted loss) | "none"   (never both)
CLASS_WEIGHT_POWER = 0.5    # weight_c = (N / (K * n_c)) ** power   (0.5 = square-root inverse frequency; this was already the default)
RUN_STAGE_A   = True        # True: compare LOSSES on validation and pick the winner | False: train FORCE_LOSS only
LOSSES        = ["ce", "reg", "coral"]
FORCE_LOSS    = None        # e.g. "ce" - required when RUN_STAGE_A = False (use Stage A's winner)
SEEDS         = [42, 43, 44]
RUN_MODE      = "resume"    # "resume": reuse / resume only runs with an identical config | "reset": archive the old run folder and start fresh
REBUILD_CACHE = False       # True: ignore the existing preprocessing cache and build it again

# ---- data locations
FGADR_DRIVE_DIR = "/content/drive/MyDrive/FGADR"   # shortcut to the shared FGADR folder (the one holding metadata.csv)
FGADR_LOCAL_DIR = "/content/fgadr"
DDR_REPO_ID     = "ctmedtech/DDR-dataset"
DDR_LOCAL_DIR   = "/content/DDR"
CACHE_ROOT      = "/content/dr_cache" if IN_COLAB else os.path.expanduser("~/dr_cache")   # preprocessed images (local disk, fast)
OUT_DIR         = "/content/drive/MyDrive/DR_B1" if IN_COLAB else "./DR_B1_out"
# ---- running on your own machine (WSL) instead of Colab: data already on disk, nothing is downloaded
LOCAL_FGADR_ROOT = "/mnt/d/Kolya/Tasks/DR-project/data/FGADR/fgadr_extracted"   # folder that holds metadata.csv
LOCAL_DDR_ROOT   = os.path.expanduser("~/dr-data/DDR")                           # folder that holds DR_grading/ and lesion_segmentation/
SAVE_CACHE_TO_DRIVE = IN_COLAB     # on Colab the local disk is wiped, so the cache is packed to Drive; locally it stays in CACHE_ROOT
CACHE_SOURCES   = ["DDR", "FGADR"]   # the cache always holds both, so both cohorts share one cache and one master split

# ---- same for all models (B1, B2, M1-M4): data + preprocessing
PREPROC_VERSION = "geom-v2"     # bump whenever FOV / crop / resize / JPEG code changes
CACHE_SIZE    = 1024
FOV_ERODE_FRAC = 0.005
JPEG_QUALITY  = 95
COLOR_MODE    = "clahe"         # "clahe" | "ben" | "none" (applied when loading, ImageNet mean/std afterwards)
# Duplicate rule = the team EDA's rule: pHash AND dHash close -> candidate; confirmed only if the vessel-pattern
# (high-pass) thumbnails also correlate >= 0.90. Fundus photos all look alike to hashes, so unconfirmed candidates are ignored.
DUP_RULE = dict(version="eda-v1", phash_thr=8, dhash_thr=10, corr_thr=0.90)
BACKBONE      = "efficientnet_b3"
PRETRAINED    = True
AUG = dict(version="aug-v2-conservative",    # Phase I: flips, small rotations, moderate brightness changes
           rot_deg=10.0,                     # uniform in [-10, +10] degrees (try 15 only as a separate ablation)
           hflip_p=0.5,                      # horizontal flip; no vertical flips / 90-degree rotations
           zoom=(0.95, 1.05),
           shift=0.03,                       # translation up to +-3 % of the image size
           brightness=(0.9, 1.1), contrast=(0.9, 1.1), gamma=(0.9, 1.1))

# ---- B1 training recipe
DROP          = 0.3
LR            = 2e-4
HEAD_LR_MULT  = 5.0
WEIGHT_DECAY  = 1e-2
WARMUP_EPOCHS = 1
EMA_DECAY     = 0.998
PATIENCE      = 4
GRAD_CLIP     = 1.0
MAX_SKIPPED_STEPS = 50      # AMP may skip a few steps with inf gradients at the start; more than this per epoch = stop
NUM_WORKERS   = min(os.cpu_count() or 2, 8)
PREP_WORKERS  = min(os.cpu_count() or 1, 16)   # image preparation: ~250 MB RAM per worker on the largest DDR photos
QA_SAMPLE_PER_DATASET = 300 # images per dataset for the colour / domain-shift QA
TTA_CANDIDATES = {"none": [()], "hflip": [(), (3,)], "flip4": [(), (3,), (2,), (2, 3)]}   # flip dims; chosen on validation only

# optional overrides (used for testing; ignore)
_OVR = json.loads(os.environ.get("B1_OVERRIDES", "{}"))
globals().update(_OVR)
FGADR_ROOT_OVERRIDE = os.environ.get("B1_FGADR_ROOT") or (None if IN_COLAB else LOCAL_FGADR_ROOT)
DDR_ROOT_OVERRIDE   = os.environ.get("B1_DDR_ROOT") or (None if IN_COLAB else LOCAL_DDR_ROOT)
if not IN_COLAB:
    for _name, _p in [("LOCAL_FGADR_ROOT", FGADR_ROOT_OVERRIDE), ("LOCAL_DDR_ROOT", DDR_ROOT_OVERRIDE)]:
        if not Path(_p).exists(): print(f"WARNING: {_name} = {_p} does not exist - set it in the config cell")

_PROFILES = {"fast":        dict(TRAIN_SIZE=512,  BATCH=8, ACCUM=2, GRAD_CKPT=False, EPOCHS=12),
             "full":        dict(TRAIN_SIZE=1024, BATCH=4, ACCUM=4, GRAD_CKPT=True,  EPOCHS=12),
             "fallback768": dict(TRAIN_SIZE=768,  BATCH=6, ACCUM=3, GRAD_CKPT=True,  EPOCHS=12)}
globals().update(_PROFILES[PROFILE])
# gradient checkpointing only saves GPU memory (same results, ~1.8x slower). 1024 px, batch 4 needs ~7.5 GB without it.
_GPU_GB = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
if PROFILE != "fast": GRAD_CKPT = _GPU_GB < 10
DRY_SIZES = dict(train=160, val=80, test=80)
if DRY_RUN:
    TRAIN_SIZE, EPOCHS, BATCH, ACCUM, GRAD_CKPT = 256, 1, 8, 1, False
globals().update({k: v for k, v in _OVR.items() if k in ("TRAIN_SIZE", "EPOCHS", "BATCH", "ACCUM", "GRAD_CKPT")})

assert IMBALANCE in ("weights", "sampler", "none")
assert set(TRAIN_SOURCES) <= set(CACHE_SOURCES) and "DDR" in TRAIN_SOURCES
assert RUN_STAGE_A or FORCE_LOSS in ("ce", "reg", "coral"), "set FORCE_LOSS to Stage A's winner when RUN_STAGE_A = False"
assert TRAIN_SIZE <= CACHE_SIZE
K = 5
LESIONS = ["MA", "HE", "EX", "SE"]
GRADE_NAMES = {0: "0 No DR", 1: "1 Mild", 2: "2 Moderate", 3: "3 Severe", 4: "4 PDR", 5: "5 Ungradable"}
COHORT = "+".join(s for s in ["DDR", "FGADR"] if s in TRAIN_SOURCES)
OUT_DIR = Path(OUT_DIR); OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE = Path(CACHE_ROOT) / f"{PREPROC_VERSION}_s{CACHE_SIZE}"; CACHE.mkdir(parents=True, exist_ok=True)
USE_AMP = DEVICE == "cuda"
# bfloat16 has the range of float32 (no overflow) and needs no loss scaling; float16 (e.g. Colab T4) overflows above 65504.
# One real 1024 px DDR photo overflowed float16 in testing - batches that overflow are recomputed in float32 (see below).
AMP_DTYPE = torch.bfloat16 if USE_AMP and torch.cuda.is_bf16_supported() else torch.float16
EVAL_BS = BATCH * 2

def seed_everything(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
seed_everything(SEEDS[0])
torch.backends.cudnn.benchmark = True
print(f"profile={PROFILE} dry_run={DRY_RUN} | train {TRAIN_SIZE}px from a {CACHE_SIZE}px cache | batch {BATCH} x accum {ACCUM} | epochs {EPOCHS} | gradient checkpointing {GRAD_CKPT} | mixed precision {str(AMP_DTYPE).split('.')[-1] if USE_AMP else 'off'}")
print(f"cohort: {COHORT} | imbalance: {IMBALANCE} (power {CLASS_WEIGHT_POWER}) | stage A: {RUN_STAGE_A} | preprocessing {PREPROC_VERSION} | aug {AUG['version']}")

# %% [markdown]
# ## 1. Preprocessing module
# Geometry = the team's `ddr_preprocess.py` (FOV crop → black outside FOV → one working scale → square pad). Changes: `find_fov` now **reports** when it falls back to the whole image, and every photo gets a SHA-256 content hash (exact-duplicate links) and full QA metadata (FOV box, FOV fraction, raw and processed size, read errors).

# %%
%%writefile b1_preprocess.py
"""Preprocessing for B1 (version geom-v2). Geometry = the team's ddr_preprocess.py."""
import hashlib
import numpy as np, cv2
cv2.setNumThreads(1)

def find_fov(img_bgr, erode_frac=0.005):
    """-> (box (y0, y1, x0, x1), FOV mask 0/1, fallback flag). fallback=True: no retina found, whole image kept."""
    h, w = img_bgr.shape[:2]
    s = 512.0 / max(h, w)
    small = cv2.resize(img_bgr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    g = small.max(axis=2).astype(np.float32)
    thr = max(15.0, 0.08 * float(g.max()))
    m = cv2.morphologyEx((g > thr).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1 or stats[1:, cv2.CC_STAT_AREA].max() < 0.1 * m.size:
        return (0, h, 0, w), np.ones((h, w), np.uint8), True
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    pts = cv2.findNonZero((labels == i).astype(np.uint8))
    fov_small = np.zeros_like(m)
    cv2.fillConvexPoly(fov_small, cv2.convexHull(pts), 1)
    k = max(1, int(round(erode_frac * max(small.shape))))
    fov_small = cv2.erode(fov_small, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    fov = cv2.resize(fov_small, (w, h), interpolation=cv2.INTER_NEAREST)
    ys, xs = np.where(fov_small > 0)
    y0, y1 = int(ys.min() / s), min(h, int(np.ceil((ys.max() + 1) / s)))
    x0, x1 = int(xs.min() / s), min(w, int(np.ceil((xs.max() + 1) / s)))
    return (y0, y1, x0, x1), fov, False

def resize_to_scale(a, size, interp_down, interp_up):
    h, w = a.shape[:2]
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    return cv2.resize(a, (nw, nh), interpolation=interp_down if s < 1 else interp_up)

def pad_square(a, size):
    h, w = a.shape[:2]
    out = np.zeros((size, size) + a.shape[2:], a.dtype)
    t, l = (size - h) // 2, (size - w) // 2
    out[t:t + h, l:l + w] = a
    return out

def preprocess_image(img_bgr, size=1024, erode_frac=0.005):
    box, fov, fallback = find_fov(img_bgr, erode_frac)
    y0, y1, x0, x1 = box
    img = img_bgr * fov[..., None]
    img = resize_to_scale(img[y0:y1, x0:x1], size, cv2.INTER_AREA, cv2.INTER_LANCZOS4)
    fov_r = resize_to_scale(fov[y0:y1, x0:x1].astype(np.float32), size, cv2.INTER_AREA, cv2.INTER_LINEAR) >= 0.5
    img = img * fov_r[..., None].astype(np.uint8)
    info = dict(box=box, fallback=fallback, fov_frac_raw=float(fov.mean()), scaled_h=img.shape[0], scaled_w=img.shape[1])
    return pad_square(img, size), pad_square(fov_r.astype(np.uint8), size), info

def phash_hex(img_bgr):
    g = cv2.cvtColor(cv2.resize(img_bgr, (32, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    d = cv2.dct(g.astype(np.float32))[:8, :8].flatten()
    return bytes(np.packbits(d > np.median(d[1:]))).hex()

# ---- colour (applied when loading, never cached)
def apply_clahe(img_rgb, fov=None, clip=2.0, grid=8):
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(lab[..., 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return out if fov is None else out * fov[..., None].astype(np.uint8)

def ben_graham(img_rgb, fov=None, sigma_frac=1 / 30):
    img = img_rgb.astype(np.float32)
    f = (img_rgb.max(axis=2) > 0 if fov is None else fov > 0).astype(np.float32)
    sigma = sigma_frac * max(img_rgb.shape[:2])
    blur = cv2.GaussianBlur(img * f[..., None], (0, 0), sigma) / np.maximum(cv2.GaussianBlur(f, (0, 0), sigma), 1e-3)[..., None]
    out = np.clip(4 * img - 4 * blur + 128, 0, 255).astype(np.uint8)
    return out * f[..., None].astype(np.uint8)

def color_transform(img_rgb, mode="clahe"):
    if mode == "none":
        return img_rgb
    fov = (img_rgb.max(axis=2) > 6).astype(np.uint8)
    return apply_clahe(img_rgb, fov) if mode == "clahe" else ben_graham(img_rgb, fov)

def process_one(rec, size, cache_dir, erode_frac=0.005, jpeg_quality=95):
    """One raw photo -> cached JPEG + QA statistics. Never raises: errors are recorded."""
    from pathlib import Path
    out = dict(key=rec["key"], ok=False, error="")
    try:
        data = np.fromfile(rec["src"], np.uint8)
        out["sha256"] = hashlib.sha256(data.tobytes()).hexdigest()
        raw = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except Exception as e:
        out["error"] = f"read error: {e}"; return out
    if raw is None or raw.size == 0:
        out["error"] = "unreadable / corrupt image"; return out
    img, fov, info = preprocess_image(raw, size, erode_frac)
    cv2.imwrite(str(Path(cache_dir) / f"{rec['key']}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    fb = fov > 0
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    y0, y1, x0, x1 = info["box"]
    out.update(ok=True, raw_h=raw.shape[0], raw_w=raw.shape[1], proc_h=img.shape[0], proc_w=img.shape[1],
               scaled_h=info["scaled_h"], scaled_w=info["scaled_w"], fov_y0=y0, fov_y1=y1, fov_x0=x0, fov_x1=x1,
               fov_fallback=bool(info["fallback"]), fov_frac_raw=info["fov_frac_raw"], fov_px=int(fb.sum()),
               fov_frac_proc=float(fb.mean()),
               brightness=float(grey[fb].mean()) if fb.any() else 0.0,
               sharpness=float(cv2.Laplacian(grey, cv2.CV_32F)[fb].var()) if fb.any() else 0.0,
               phash=phash_hex(img))
    return out

def dup_features(path, side=512):
    """Same features as the team EDA: FOV crop -> pHash, dHash (imagehash definitions) + vessel-pattern thumbnail."""
    from PIL import Image
    import scipy.fftpack as fp
    with Image.open(path) as im:
        im = im.convert("RGB"); s = side / max(im.size)
        im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.BILINEAR)
    a = np.asarray(im); ys, xs = np.where(a.max(axis=2) > 15)
    crop = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)) if len(xs) else im
    g = crop.convert("L")
    p = np.asarray(g.resize((32, 32), Image.LANCZOS), np.float64)
    d = fp.dct(fp.dct(p, axis=0), axis=1)[:8, :8]
    ph = np.packbits((d > np.median(d)).ravel())
    q = np.asarray(g.resize((9, 8), Image.LANCZOS), np.float64)
    dh = np.packbits((q[:, 1:] > q[:, :-1]).ravel())
    gc = np.asarray(g.resize((128, 128), Image.BILINEAR), np.float32)
    inner = cv2.erode((gc > 15).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0       # drop the FOV rim
    hp = (gc - cv2.GaussianBlur(gc, (0, 0), 6)) * inner                                   # vessels/structure, not illumination
    t = cv2.resize(hp, (32, 32), interpolation=cv2.INTER_AREA).ravel()
    return ph, dh, ((t - t.mean()) / (t.std() + 1e-6)).astype(np.float32)

# %%
sys.path.insert(0, os.getcwd())
import importlib, b1_preprocess as P
importlib.reload(P)

# %% [markdown]
# ## 2. Core functions
# Everything the notebook relies on, defined once and tested in section 2.9 on synthetic data before any real data is touched.
# ### 2.1 Metrics and threshold decoding (validated)
# The old `qwk()` crashed with `'list' argument must have no negative elements`. With four sorted thresholds `np.digitize` can only return 0–4, so the threshold search was **not** the cause. The negative values came from **non-finite model outputs**: for the regression head `np.clip(np.rint(nan), 0, 4).astype(int)` is a huge negative integer. The functions below refuse invalid input with a descriptive error instead of hiding it, and training now stops at the first non-finite output (section 2.6).

# %%
def _as_grades(a, name, K=5):
    a0 = np.asarray(a).reshape(-1)
    if a0.size and not np.isfinite(a0.astype(np.float64)).all():
        bad = np.where(~np.isfinite(a0.astype(np.float64)))[0]
        raise ValueError(f"{name} contains NaN/inf at positions {bad[:10].tolist()} (values {a0[bad[:5]].tolist()})")
    if a0.size and not np.all(a0 == np.round(a0)):
        raise ValueError(f"{name} must be integer grades; got e.g. {a0[a0 != np.round(a0)][:5].tolist()}")
    a0 = a0.astype(np.int64)
    bad = (a0 < 0) | (a0 >= K)
    if bad.any():
        raise ValueError(f"{name} outside 0..{K-1}: invalid values {np.unique(a0[bad]).tolist()} at positions {np.where(bad)[0][:10].tolist()}")
    return a0

def qwk(y, p, K=5):
    y0, p0 = np.asarray(y).reshape(-1), np.asarray(p).reshape(-1)
    if y0.size == 0 or y0.size != p0.size:
        raise ValueError(f"QWK expects equal non-empty arrays; got y={y0.shape}, p={p0.shape}")
    y0, p0 = _as_grades(y0, "QWK true labels", K), _as_grades(p0, "QWK predictions", K)
    O = np.zeros((K, K), dtype=np.float64)
    np.add.at(O, (y0, p0), 1.0)
    E = np.outer(O.sum(1), O.sum(0)) / max(O.sum(), 1.0)
    W = (np.arange(K)[:, None] - np.arange(K)[None, :]) ** 2 / float((K - 1) ** 2)
    denom = float((W * E).sum())
    return float(1.0 - (W * O).sum() / denom) if denom > 0 else 0.0

def check_scores(score, ctx=""):
    s = np.asarray(score, dtype=np.float64)
    if not np.isfinite(s).all():
        bad = np.where(~np.isfinite(s.reshape(len(s), -1)).any(1))[0]
        raise FloatingPointError(f"{ctx}: {len(bad)} non-finite model scores (rows {bad[:10].tolist()})")
    return s

def apply_thresholds(score, th, K=5):
    score = np.asarray(score, dtype=np.float64).reshape(-1)
    th = np.asarray(th, dtype=np.float64).reshape(-1)
    if th.size != K - 1 or not np.isfinite(th).all():
        raise ValueError(f"Expected {K-1} finite thresholds; got {th}")
    if not np.isfinite(score).all():
        raise ValueError("Non-finite regression/ordinal scores passed to apply_thresholds")
    pred = np.searchsorted(np.sort(th), score, side="right").astype(np.int64)
    if np.any((pred < 0) | (pred >= K)):
        raise RuntimeError("Threshold decoder produced an invalid grade")
    return pred

def tune_thresholds(score, y, init=(0.5, 1.5, 2.5, 3.5), rounds=3, gap=0.02, n_cand=80, K=5):
    """Coordinate ascent on the 4 cut-points, maximising QWK. VALIDATION data only.
    Candidate range follows the scores (also below 0 / above 4); thresholds stay strictly ordered."""
    score = check_scores(np.asarray(score, dtype=np.float64).reshape(-1), "tune_thresholds")
    y = _as_grades(y, "tune_thresholds labels", K)
    if score.size != y.size or score.size == 0:
        raise ValueError(f"score/label size mismatch: {score.size} vs {y.size}")
    lo_g = min(float(score.min()), init[0]) - 0.5
    hi_g = max(float(score.max()), init[-1]) + 0.5
    th = [float(t) for t in init]
    for _ in range(rounds):
        for i in range(K - 1):
            lo = th[i - 1] + gap if i > 0 else lo_g
            hi = th[i + 1] - gap if i < K - 2 else hi_g
            if not lo < hi:
                continue                                   # no valid interval: keep the current value
            cands = np.unique(np.concatenate([np.linspace(lo, hi, n_cand), [th[i]]]))
            vals = [qwk(y, apply_thresholds(score, th[:i] + [c] + th[i + 1:])) for c in cands]
            th[i] = float(cands[int(np.argmax(vals))])
    assert np.isfinite(th).all() and all(a < b for a, b in zip(th, th[1:])), f"bad thresholds {th}"
    return th

def grading_metrics(y, pred, score=None):
    y, pred = _as_grades(y, "labels"), _as_grades(pred, "predictions")
    cm = confusion_matrix(y, pred, labels=range(5))
    rec = recall_score(y, pred, labels=range(5), average=None, zero_division=0)
    yb, pb = y >= 2, pred >= 2
    out = dict(qwk=qwk(y, pred), macro_f1=f1_score(y, pred, labels=range(5), average="macro", zero_division=0),
               acc=float((y == pred).mean()), mae=float(np.abs(y - pred).mean()), recall=rec.round(4).tolist(), cm=cm.tolist(),
               ref_sens=float((pb & yb).sum() / max(yb.sum(), 1)), ref_spec=float((~pb & ~yb).sum() / max((~yb).sum(), 1)))
    if score is not None and len(np.unique(yb)) == 2: out["ref_auc"] = float(roc_auc_score(yb, check_scores(score, "AUC")))
    return out

def bootstrap_ci(y, pred, fn=qwk, B=1000, seed=0):
    rng = np.random.default_rng(seed); y, pred = np.asarray(y), np.asarray(pred)
    v = [fn(y[i], pred[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(B))]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

def paired_bootstrap(y, pred_a, pred_b, fn=qwk, B=1000, seed=0):
    """metric(A) - metric(B) on resampled test images (the same images for both models)."""
    rng = np.random.default_rng(seed); y, a, b = map(np.asarray, (y, pred_a, pred_b)); d = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y)); d.append(fn(y[i], a[i]) - fn(y[i], b[i]))
    d = np.array(d)
    return dict(diff=float(fn(y, a) - fn(y, b)), ci=(float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))), p_not_better=float((d <= 0).mean()))

# %% [markdown]
# ### 2.2 Leakage control and splits
# * Duplicate **edges** (same rule as the team EDA): a pair is a *candidate* when pHash ≤ 8 **and** dHash ≤ 10 bits apart (FOV-cropped photo), and a *confirmed* near-duplicate only when the correlation of the high-pass (vessel-pattern) thumbnails is also ≥ 0.90. Fundus photos all look alike to hashes, so unconfirmed candidates are ignored. Identical file content (SHA-256) and identical photo stem inside one dataset are always edges. Edges are joined into connected groups.
# * A **train** photo is dropped if its group contains any grading **or** segmentation val/test photo.
# * A **val** photo is dropped if its group contains a grading **or** segmentation test photo (the old code only looked at grading test).
# * The **master split** does not depend on the cohort, so DDR-only and DDR+FGADR get the same DDR val/test images by construction. FGADR is training-only. Grade 5 (ungradable) never enters a grading set. No patient IDs exist, so this is an image-level (not patient-level) split.

# %%
def build_groups(meta, ph=None, dh=None, thumb=None, rule=DUP_RULE):
    """ph, dh: [N, 8] uint8 packed hashes; thumb: [N, D] standardised vessel thumbnails (rows aligned with meta).
    -> (group id per photo, report, DataFrame of hash candidates with their correlation and verdict)."""
    n = len(meta); edges = []; rep = {}
    cand = pd.DataFrame(columns=["i", "j", "phash_dist", "dhash_dist", "thumb_corr", "confirmed"])
    if ph is not None and n:
        bp = np.unpackbits(ph, axis=1).astype(np.float32) * 2 - 1; bd = np.unpackbits(dh, axis=1).astype(np.float32) * 2 - 1
        rr, cc = [], []
        for i0 in range(0, n, 1024):
            hp = (64 - bp[i0:i0 + 1024] @ bp.T) / 2; hd = (64 - bd[i0:i0 + 1024] @ bd.T) / 2
            r, c = np.nonzero((hp <= rule["phash_thr"] + 0.5) & (hd <= rule["dhash_thr"] + 0.5)); keep = r + i0 < c
            rr.append(r[keep] + i0); cc.append(c[keep])
        r, c = np.concatenate(rr).astype(int), np.concatenate(cc).astype(int)
        corr = np.concatenate([np.einsum("ij,ij->i", thumb[r[k:k + 50000]], thumb[c[k:k + 50000]]) / thumb.shape[1]
                               for k in range(0, len(r), 50000)]) if len(r) else np.zeros(0)
        conf = corr >= rule["corr_thr"]
        cand = pd.DataFrame(dict(i=r, j=c, phash_dist=np.unpackbits(ph[r] ^ ph[c], axis=1).sum(1),
                                 dhash_dist=np.unpackbits(dh[r] ^ dh[c], axis=1).sum(1), thumb_corr=corr.round(3), confirmed=conf))
        edges.append(np.stack([r[conf], c[conf]], 1))
        rep.update(hash_candidates=int(len(r)), confirmed_near_duplicates=int(conf.sum()), rejected_candidates=int((~conf).sum()))
    def group_edges(cols):
        e = [(idx[0], j) for idx in meta.groupby(cols).indices.values() if len(idx) > 1 for j in idx[1:]]
        return np.array(e, int).reshape(-1, 2)
    if "sha256" in meta:
        ex = group_edges(["sha256"]); edges.append(ex); rep["exact_content_links"] = int(len(ex))
    st = group_edges(["dataset", "stem"]); edges.append(st); rep["same_stem_links"] = int(len(st))
    E = np.concatenate(edges) if edges else np.zeros((0, 2), int)
    _, groups = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)), directed=False)
    gs = pd.Series(groups).value_counts()
    rep.update(groups=int(len(gs)), groups_with_more_than_1=int((gs > 1).sum()), largest_group=int(gs.max()) if len(gs) else 0)
    return groups, rep, cand

def master_split(meta):
    """meta needs: dataset, kind, split, seg_split, grade, group. Adds drop_reason + master_split (cohort-independent)."""
    m = meta.copy()
    held_any = set(m.loc[m.split.isin(["val", "test"]) | m.seg_split.isin(["val", "test"]), "group"])
    test_any = set(m.loc[(m.split == "test") | (m.seg_split == "test"), "group"])
    m["drop_reason"] = ""
    m.loc[(m.split == "train") & m.group.isin(held_any), "drop_reason"] = "train photo shares a group with a val/test photo (either task)"
    m.loc[(m.split == "val") & m.group.isin(test_any), "drop_reason"] = "val photo shares a group with a test photo (either task)"
    ok = (m.kind == "grade") & m.grade.between(0, 4) & (m.drop_reason == "")
    ok &= (m.dataset == "DDR") | (m.split == "train")              # FGADR is only ever training data
    m["master_split"] = np.where(ok, m.split, "")
    return m

def cohort_split(master, sources):
    m = master.copy()
    keep = (m.master_split != "") & ((m.master_split != "train") | m.dataset.isin(sources))
    m["final_split"] = np.where(keep, m.master_split, "")
    return m

def check_split_integrity(m, ctx=""):
    sets = {sp: m[m.final_split == sp] for sp in ["train", "val", "test"]}
    for sp, d in sets.items():
        assert len(d), f"{ctx}: {sp} split is empty"
        g = d.grade.values
        assert np.all(np.isin(g, range(5))), f"{ctx}: {sp} has grades outside 0-4: {sorted(set(g) - set(range(5)))}"
        assert (d.kind == "grade").all(), f"{ctx}: {sp} contains segmentation-only records"
    assert not (sets["val"].dataset != "DDR").any() and not (sets["test"].dataset != "DDR").any(), f"{ctx}: non-DDR photo in val/test"
    missing = sorted(set(range(5)) - set(sets["train"].grade))
    if missing: raise ValueError(f"{ctx}: training split has no images of grade(s) {missing}")
    held_any = set(m.loc[m.split.isin(["val", "test"]) | m.seg_split.isin(["val", "test"]), "group"])
    test_any = set(m.loc[(m.split == "test") | (m.seg_split == "test"), "group"])
    assert not (set(sets["train"].group) & held_any), f"{ctx}: a training photo shares a group with a held-out photo"
    assert not (set(sets["val"].group) & test_any), f"{ctx}: a validation photo shares a group with a test photo"
    return sets

# %% [markdown]
# ### 2.3 Cache signature
# The cache is only reused if its signature matches the current preprocessing settings and it contains every required source and photo. Otherwise the notebook stops (set `REBUILD_CACHE = True`).

# %%
SIG_PARAMS = ["version", "cache_size", "fov_erode_frac", "interp", "jpeg_quality"]
def cache_params():
    return dict(version=PREPROC_VERSION, cache_size=CACHE_SIZE, fov_erode_frac=FOV_ERODE_FRAC,
                interp="fov-crop; INTER_AREA down / LANCZOS4 up; square pad", jpeg_quality=JPEG_QUALITY)

def keys_sha(keys): return hashlib.sha256("\n".join(sorted(map(str, keys))).encode()).hexdigest()

def verify_cache(saved, expected, required_sources, cache_dir=None, required_keys=None):
    """-> list of problems (empty = cache usable)."""
    if not saved: return ["no cache_signature.json (cache built by an older notebook version)"]
    probs = [f"{k}: cache has {saved.get(k)!r}, config needs {expected[k]!r}" for k in SIG_PARAMS if saved.get(k) != expected[k]]
    miss_src = sorted(set(required_sources) - set(saved.get("sources", [])))
    if miss_src: probs.append(f"cache does not contain source(s) {miss_src}")
    keys = saved.get("keys", [])
    if keys_sha(keys) != saved.get("keys_sha"): probs.append("key list does not match its checksum")
    if required_keys is not None:
        miss = sorted(set(required_keys) - set(keys))
        if miss: probs.append(f"{len(miss)} required photos are not in the cache, e.g. {miss[:3]}")
    if cache_dir is not None:
        gone = [k for k in keys if not (Path(cache_dir) / f"{k}.jpg").exists()]
        if gone: probs.append(f"{len(gone)} cached files are missing on disk, e.g. {gone[:3]}")
    return probs

# %% [markdown]
# ### 2.4 Experiment identity (no stale checkpoints or results)
# Every configuration that can change a result is hashed. The experiment folder name contains the hash, every `config.json`, checkpoint, prediction file and result stores it, and anything with a different hash is **never** reused: the notebook stops with the list of differing settings. `RUN_MODE="reset"` archives an old run folder instead of resuming it.

# %%
def fingerprint(d): return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:10]

def prepare_run(run_dir, cfg, mode="resume"):
    run_dir = Path(run_dir); h = fingerprint(cfg)
    if mode == "reset" and run_dir.exists():
        dst = run_dir.with_name(run_dir.name + time.strftime("_archived_%Y%m%d-%H%M%S"))
        run_dir.rename(dst); print("archived old run ->", dst)
    run_dir.mkdir(parents=True, exist_ok=True)
    f = run_dir / "config.json"
    if f.exists():
        old = json.load(open(f))
        if old.get("config_hash") != h:
            diff = sorted(k for k in set(old) | set(cfg) if k != "config_hash" and json.dumps(old.get(k), sort_keys=True, default=str) != json.dumps(cfg.get(k), sort_keys=True, default=str))
            raise RuntimeError(f"{run_dir} belongs to a different configuration (differs in {diff}). Use RUN_MODE='reset' or a new folder.")
    else:
        json.dump({**cfg, "config_hash": h}, open(f, "w"), indent=1, default=str)
    return h

def check_hash(obj, h, what):
    got = obj.get("config_hash") if isinstance(obj, dict) else None
    if got != h: raise RuntimeError(f"{what} was produced by config {got}, current config is {h} - refusing to reuse it")

# %% [markdown]
# ### 2.5 Class imbalance: weights and sampler
# `weights`: class-weighted loss, `weight_c ∝ (N / (K·n_c))^power` (square-root inverse frequency at power 0.5, normalised to mean sample weight 1).
# `sampler`: the same weights drive a seeded `WeightedRandomSampler`; the loss is **unweighted**. Expected sampling share of class c ∝ `n_c^(1 − power)`.
# `none`: natural sampling, unweighted loss. Never weights and sampler together.

# %%
def compute_class_weights(counts, power=CLASS_WEIGHT_POWER):
    n = np.asarray(counts, dtype=np.float64)
    if (n <= 0).any(): raise ValueError(f"class(es) {np.where(n <= 0)[0].tolist()} have no training images - cannot weight them")
    w = (n.sum() / (len(n) * n)) ** power
    return w / ((w * n).sum() / n.sum())                 # mean weight over training samples = 1

def make_sampler(grades, power, seed):
    g = np.asarray(grades); n = np.bincount(g, minlength=K)
    w = compute_class_weights(n, power)[g]
    gen = torch.Generator().manual_seed(int(seed))
    return torch.utils.data.WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(g), replacement=True, generator=gen), gen

def expected_sampling(counts, power):
    n = np.asarray(counts, float); p = n * compute_class_weights(n, power); return p / p.sum()

# %% [markdown]
# ### 2.6 Data pipeline and conservative augmentation
# CPU: decode the cached 1024 px JPEG → resize to `TRAIN_SIZE` (area) → colour transform. GPU augmentation (training only): rotation ±`AUG["rot_deg"]`°, horizontal flip, zoom 0.95–1.05, shift ±3 %, brightness / contrast / gamma 0.9–1.1. Validation and test are deterministic and unaugmented.
# *(For B2 / M1–M3: every geometric transform must be applied identically to the masks with nearest-neighbour interpolation; photometric transforms never touch masks.)*

# %%
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

class GradingDS(torch.utils.data.Dataset):
    def __init__(self, df, size=None):
        self.keys, self.y = df.key.tolist(), df.grade.astype(int).values
        self.size = size or TRAIN_SIZE
    def __len__(self): return len(self.keys)
    def __getitem__(self, i):
        p = str(CACHE / f"{self.keys[i]}.jpg")
        img = cv2.imread(p, cv2.IMREAD_REDUCED_COLOR_2 if self.size * 2 == CACHE_SIZE else cv2.IMREAD_COLOR)
        if img is None: raise FileNotFoundError(f"cached image missing or unreadable: {p}")
        if img.shape[0] != self.size: img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        rgb = P.color_transform(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), COLOR_MODE)
        return torch.from_numpy(np.ascontiguousarray(rgb)), int(self.y[i])

def make_loader(df, train, seed=0, imbalance=None):
    """-> (DataLoader, torch.Generator used for shuffling/sampling, or None)."""
    imbalance = imbalance or IMBALANCE
    ds = GradingDS(df)
    kw = dict(num_workers=NUM_WORKERS, pin_memory=DEVICE == "cuda")
    if NUM_WORKERS > 0:
        kw.update(persistent_workers=train, prefetch_factor=4)
        if sys.platform.startswith("linux"):
            kw["multiprocessing_context"] = "fork"    # Python 3.14 defaults to forkserver, which cannot see classes defined in a notebook
    if not train:
        return torch.utils.data.DataLoader(ds, batch_size=EVAL_BS, shuffle=False, **kw), None
    if imbalance == "sampler":
        sampler, gen = make_sampler(df.grade.values, CLASS_WEIGHT_POWER, seed)
        return torch.utils.data.DataLoader(ds, batch_size=BATCH, sampler=sampler, drop_last=True, **kw), gen
    gen = torch.Generator().manual_seed(int(seed))
    return torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=True, generator=gen, drop_last=True, **kw), gen

def prep(x_uint8, train, aug=None):
    """uint8 [B,H,W,3] on device -> normalised float [B,3,H,W] (+ conservative GPU augmentation when train=True)."""
    aug = aug or AUG
    x = x_uint8.permute(0, 3, 1, 2).float() / 255.0
    if train:
        B, dev = x.shape[0], x.device
        U = lambda lo, hi: lo + (hi - lo) * torch.rand(B, device=dev)
        ang = U(-1, 1) * math.radians(aug["rot_deg"])
        scale = U(*aug["zoom"])
        flip = torch.where(torch.rand(B, device=dev) < aug["hflip_p"], -1.0, 1.0)
        tx, ty = U(-1, 1) * 2 * aug["shift"], U(-1, 1) * 2 * aug["shift"]          # affine_grid coordinates span 2 units
        c, s = torch.cos(ang) / scale, torch.sin(ang) / scale
        theta = torch.stack([torch.stack([c * flip, -s, tx], 1), torch.stack([s * flip, c, ty], 1)], 1)
        x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), mode="bilinear", padding_mode="zeros", align_corners=False)
        fov = (x.amax(1, keepdim=True) > 0.02).float()
        bright = U(*aug["brightness"]).view(B, 1, 1, 1)
        contr = U(*aug["contrast"]).view(B, 1, 1, 1)
        gamma = U(*aug["gamma"]).view(B, 1, 1, 1)
        mu = (x * fov).sum((1, 2, 3), keepdim=True) / (fov.sum((1, 2, 3), keepdim=True) * 3 + 1e-6)
        x = ((x - mu) * contr + mu) * bright
        x = x.clamp(0, 1) ** gamma * fov
    x = (x - MEAN.to(x.device)) / STD.to(x.device)
    return x.contiguous(memory_format=torch.channels_last) if x.is_cuda else x

# %% [markdown]
# ### 2.7 Model and losses
# * EfficientNet-B3 → feature map → **GAP + GMP** → dropout → head (unchanged architecture). The head runs in **float32** even under mixed precision, so its outputs cannot overflow float16.
# * **CORAL fix:** the four cut-points are `t0, t0 + softplus(d1), t0 + softplus(d1) + softplus(d2), …`, so they are always ordered, and the logits are `score − t_k`. The cumulative probabilities P(y > k) are therefore non-increasing in k for every image. (Old CORAL checkpoints are a different model and are not reused: the head version is part of the experiment hash.)

# %%
class GradeNet(nn.Module):
    def __init__(self, name, head, pretrained=True, drop=0.3, grad_ckpt=False):
        super().__init__()
        self.head_type = head
        self.backbone = timm.create_model(name, pretrained=pretrained, num_classes=0, global_pool="")
        if grad_ckpt:
            try: self.backbone.set_grad_checkpointing(True)
            except Exception as e: print("gradient checkpointing not available for this backbone:", e)
        nf = self.backbone.num_features
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(2 * nf, {"ce": 5, "reg": 1, "coral": 1}[head], bias=head != "coral")
        if head == "coral":
            self.coral_t0 = nn.Parameter(torch.tensor(-1.5))
            self.coral_dt = nn.Parameter(torch.full((3,), math.log(math.e - 1.0)))      # softplus(.) = 1 -> cut-points -1.5, -0.5, 0.5, 1.5
        if head == "reg":
            nn.init.constant_(self.fc.bias, 1.0)
    def coral_thresholds(self):
        return torch.cat([self.coral_t0.view(1), self.coral_t0 + torch.cumsum(F.softplus(self.coral_dt), 0)])
    def head_forward(self, f):
        with torch.autocast(device_type=f.device.type, enabled=False):
            f = f.float()
            z = torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1)
            o = self.fc(self.drop(z))
            return o - self.coral_thresholds()[None, :] if self.head_type == "coral" else o
    def forward(self, x):
        return self.head_forward(self.backbone.forward_features(x))

HEAD_PARAM_PREFIXES = ("fc.", "coral_")

class EMA:
    def __init__(self, model, decay):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters(): p.requires_grad_(False)
        self.decay, self.n = decay, 0
    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point: v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else: v.copy_(msd[k])

def criterion(out, y, head, sw):
    """sw = per-sample weight (all ones unless IMBALANCE == 'weights')."""
    out = out.float()
    if head == "ce":    l = F.cross_entropy(out, y, reduction="none")
    elif head == "reg": l = F.smooth_l1_loss(out.squeeze(1), y.float(), reduction="none")
    else:
        lv = (y[:, None] > torch.arange(4, device=y.device)[None, :]).float()
        l = F.binary_cross_entropy_with_logits(out, lv, reduction="none").sum(1)
    return (l * sw).sum() / sw.sum()

def to_repr(out, head):
    out = out.float()
    return F.softmax(out, 1) if head == "ce" else out.squeeze(1) if head == "reg" else torch.sigmoid(out)

def decode(rep, head):
    """representation -> (continuous score, natural hard prediction). Refuses non-finite input."""
    rep = check_scores(rep, f"decode({head})")
    if head == "ce":   score, pred = rep @ np.arange(5), rep.argmax(1)
    elif head == "reg": score, pred = rep.reshape(-1), np.clip(np.rint(rep.reshape(-1)), 0, 4).astype(int)
    else:               score, pred = rep.sum(1), (rep > 0.5).sum(1).astype(int)
    return score, _as_grades(pred, f"natural predictions ({head})")

# %% [markdown]
# ### 2.8 One training epoch (correct gradient accumulation + finite checks)
# * Optimiser steps per epoch = `ceil(batches / ACCUM)`; the last, partial window is stepped too, and each window's loss is divided by its real size.
# * Stops with epoch/batch/run context at the first non-finite output or loss. Under mixed precision a step with inf gradients is skipped by the scaler (normal at the start); more than `MAX_SKIPPED_STEPS` in one epoch stops training. Parameters and BatchNorm buffers are checked after every epoch.

# %%
def train_one_epoch(model, dl, opt, sched, scaler, ema, head, class_w, accum, ctx="", prep_fn=None, max_skipped=MAX_SKIPPED_STEPS):
    prep_fn = prep_fn or prep
    dev = next(model.parameters()).device
    model.train(); opt.zero_grad(set_to_none=True)
    n = len(dl); steps = skipped = nb = fp32_redo = 0; run_loss = 0.0; seen = np.zeros(K, int)
    for it, (x, y) in enumerate(tqdm(dl, desc=ctx, leave=False) if ctx else dl):
        win = min(accum, n - (it // accum) * accum)                     # size of this accumulation window
        x = prep_fn(x.to(dev, non_blocking=True), True); y = y.to(dev, non_blocking=True)
        amp_on = USE_AMP and dev.type == "cuda"
        with torch.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=amp_on):
            out = model(x)
        if not torch.isfinite(out).all() and amp_on:
            fp32_redo += 1                                                # half-precision overflow: redo this batch in float32
            out = model(x)
        if not torch.isfinite(out).all():
            raise FloatingPointError(f"{ctx}: non-finite model outputs at batch {it} (head {head}), also in float32")
        sw = class_w[y] if class_w is not None else torch.ones(len(y), device=dev)
        l = criterion(out, y, head, sw)
        if not torch.isfinite(l):
            raise FloatingPointError(f"{ctx}: non-finite loss {float(l)} at batch {it} (head {head})")
        scaler.scale(l / win).backward()
        if (it + 1) % accum == 0 or it + 1 == n:
            scaler.unscale_(opt)
            gn = nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            if not torch.isfinite(gn):
                if not scaler.is_enabled():
                    raise FloatingPointError(f"{ctx}: non-finite gradients at batch {it} (head {head})")
                skipped += 1
                if skipped > max_skipped:
                    raise FloatingPointError(f"{ctx}: {skipped} optimiser steps skipped for inf/NaN gradients - training is unstable")
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); ema.update(model); steps += 1
        run_loss += float(l); nb += 1; seen += np.bincount(y.cpu().numpy(), minlength=K)
    bad = [k for k, v in model.state_dict().items() if v.dtype.is_floating_point and not torch.isfinite(v).all()]
    if bad: raise FloatingPointError(f"{ctx}: non-finite parameters/buffers after the epoch: {bad[:5]}")
    return dict(loss=run_loss / max(nb, 1), steps=steps, skipped=skipped, fp32_redo=fp32_redo, seen=seen.tolist())

def steps_per_epoch(n_batches, accum): return math.ceil(n_batches / accum)

# %% [markdown]
# ### 2.9 Self-tests (synthetic data — run on every execution)
# These run in under a minute without any dataset. If one fails, the notebook stops here.

# %%
TEST_REPORT = []
def _test(name, fn):
    t0 = time.time()
    try:
        fn(); TEST_REPORT.append((name, "PASS", f"{time.time() - t0:.1f}s")); print(f"PASS  {name}")
    except Exception as e:
        TEST_REPORT.append((name, "FAIL", repr(e))); print(f"FAIL  {name}: {e!r}"); raise

def t_qwk_agrees():
    r = np.random.default_rng(0); y, p = r.integers(0, 5, 500), r.integers(0, 5, 500)
    assert abs(qwk(y, p) - cohen_kappa_score(y, p, weights="quadratic")) < 1e-9
    y2 = np.clip(y + r.integers(-1, 2, 500), 0, 4)
    assert abs(qwk(y, y2) - cohen_kappa_score(y, y2, weights="quadratic")) < 1e-9

def t_negative_scores():
    s = np.array([-1.2, -0.8, 0.2, 1.2, 4.8])
    for th in [(0.5, 1.5, 2.5, 3.5), (-1.0, -0.5, 0.0, 4.0), (-3, -2, -1.5, -1.0), (5, 6, 7, 8)]:
        p = apply_thresholds(s, th); assert p.min() >= 0 and p.max() <= 4, (th, p)
        qwk(np.array([0, 0, 1, 2, 4]), p)

def t_invalid_inputs():
    for y, p, word in [([-1, 0, 1], [0, 0, 1], "true labels"), ([0, 1, 2], [0, 1, 5], "predictions"), ([0, 1, 2], [0, np.nan, 1], "NaN")]:
        try: qwk(y, p)
        except ValueError as e: assert word in str(e) and "bincount" not in str(e), str(e)
        else: raise AssertionError("invalid input was accepted")
    try: decode(np.array([[0.1], [np.nan]]), "reg")
    except FloatingPointError: pass
    else: raise AssertionError("NaN regression output was accepted")

def t_tune_thresholds():
    r = np.random.default_rng(1); y = np.repeat(np.arange(5), 40)
    s = y + r.normal(0, 0.6, len(y)) - 1.5                           # includes many negative scores
    th = tune_thresholds(s, y)
    assert len(th) == 4 and np.isfinite(th).all() and all(a < b for a, b in zip(th, th[1:]))
    p = apply_thresholds(s, th); assert p.min() >= 0 and p.max() <= 4
    assert qwk(y, p) >= qwk(y, apply_thresholds(s, (0.5, 1.5, 2.5, 3.5))) - 1e-12

def t_heads_forward_backward():
    x = torch.randn(4, 3, 64, 64, device=DEVICE); y = torch.tensor([0, 1, 3, 4], device=DEVICE)
    for h in ["ce", "reg", "coral"]:
        m = GradeNet(BACKBONE, h, pretrained=False).to(DEVICE).train()
        with torch.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
            out = m(x)
        assert out.dtype == torch.float32 and torch.isfinite(out).all(), h
        l = criterion(out, y, h, torch.ones(4, device=DEVICE)); assert torch.isfinite(l), h
        l.backward()
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None), h
        sc, pr = decode(to_repr(out.detach(), h).cpu().numpy(), h); assert pr.min() >= 0 and pr.max() <= 4
        del m

def t_coral_monotone():
    m = GradeNet(BACKBONE, "coral", pretrained=False).to(DEVICE)
    with torch.no_grad():
        m.coral_dt.copy_(torch.tensor([-5.0, 0.3, 4.0])); m.coral_t0.fill_(2.0)
        t = m.coral_thresholds(); assert torch.all(t[1:] > t[:-1]), t
        pr = torch.sigmoid(m(torch.randn(6, 3, 64, 64, device=DEVICE)))
    assert torch.all(pr[:, 1:] <= pr[:, :-1] + 1e-6), pr

def t_grad_accumulation():
    class Tiny(nn.Module):
        def __init__(s): super().__init__(); s.l = nn.Linear(3, 5)
        def forward(s, x): return s.l(x.float().mean((2, 3)) if x.ndim == 4 else x.float())
    m = Tiny().to(DEVICE); opt = torch.optim.SGD(m.parameters(), lr=0.1)
    counter = {"n": 0}
    opt.register_step_post_hook(lambda *a, **k: counter.__setitem__("n", counter["n"] + 1))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    data = [(torch.randint(0, 255, (2, 8, 8, 3), dtype=torch.uint8), torch.tensor([0, 1])) for _ in range(7)]
    w0 = m.l.weight.detach().clone()
    r = train_one_epoch(m, data, opt, sched, torch.amp.GradScaler("cuda", enabled=False), EMA(m, 0.9), "ce", None, accum=3,
                        prep_fn=lambda x, train: x.permute(0, 3, 1, 2).float() / 255)
    assert r["steps"] == steps_per_epoch(7, 3) == 3 and counter["n"] == 3, (r, counter)
    assert not torch.equal(w0, m.l.weight.detach())

def t_fp16_overflow_redo():
    """A batch whose float16 forward overflows must be recomputed in float32, not crash."""
    global AMP_DTYPE
    if DEVICE != "cuda": return
    old = AMP_DTYPE; AMP_DTYPE = torch.float16
    try:
        class Big(nn.Module):
            def __init__(s): super().__init__(); s.l = nn.Linear(3, 5)
            def forward(s, x): return s.l(x.float().mean((2, 3)))
        m = Big().to(DEVICE)
        with torch.no_grad(): m.l.weight.fill_(1e5); m.l.bias.zero_()       # outputs ~1e5 > float16 max (65504)
        opt = torch.optim.SGD(m.parameters(), lr=1e-9); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
        data = [(torch.full((2, 8, 8, 3), 200, dtype=torch.uint8), torch.tensor([0, 1])) for _ in range(2)]
        r = train_one_epoch(m, data, opt, sched, torch.amp.GradScaler("cuda", enabled=False), EMA(m, 0.9), "ce", None, accum=1,
                            prep_fn=lambda x, train: x.permute(0, 3, 1, 2).float() / 255)
        assert r["fp32_redo"] == 2, r
    finally:
        AMP_DTYPE = old

def t_class_weights():
    w = compute_class_weights([1844, 300, 1810, 575, 615], 0.5); n = np.array([1844, 300, 1810, 575, 615])
    assert np.isfinite(w).all() and (w > 0).all() and abs((w * n).sum() / n.sum() - 1) < 1e-9
    assert w[1] > w[0]                                              # rarer class gets the larger weight
    try: compute_class_weights([10, 0, 5, 5, 5])
    except ValueError as e: assert "no training images" in str(e)
    else: raise AssertionError("absent class was accepted")

def t_sampler():
    g = np.repeat(np.arange(5), [500, 30, 300, 40, 80])
    a = list(make_sampler(g, 0.5, 7)[0]); b = list(make_sampler(g, 0.5, 7)[0]); c = list(make_sampler(g, 0.5, 8)[0])
    assert a == b and a != c
    share = np.bincount(g[a], minlength=5) / len(a); nat = np.bincount(g, minlength=5) / len(g)
    assert share[1] > nat[1] and share[3] > nat[3] and share[0] < nat[0], (share, nat)
    assert np.allclose(share, expected_sampling(np.bincount(g), 0.5), atol=0.05)

def t_duplicate_confirmation():
    """Hash candidates are linked only when the vessel thumbnails confirm them; identical files always link."""
    rng = np.random.default_rng(0)
    ph = np.zeros((5, 8), np.uint8); dh = np.zeros((5, 8), np.uint8); ph[4] = 255     # 0-3 all hash-identical, 4 is far
    T = rng.standard_normal((5, 1024)).astype(np.float32)
    T[1] = T[0] + 0.1 * rng.standard_normal(1024)                                      # 1 = 0 re-encoded -> confirmed
    T = (T - T.mean(1, keepdims=True)) / T.std(1, keepdims=True)
    m = pd.DataFrame(dict(key=list("abcde"), dataset="DDR", stem=list("abcde"), sha256=["s0", "s1", "s2", "s3", "s2"]))
    g, rep, cand = build_groups(m, ph, dh, T)
    assert g[0] == g[1] and g[2] != g[0] and g[3] not in (g[0], g[2]) and g[4] == g[2], g
    assert rep["hash_candidates"] == 6 and rep["confirmed_near_duplicates"] == 1, rep

def _toy_meta():
    rows, gid = [], 0
    for sp in ["train", "val", "test"]:
        for g in range(6):                       # grade 5 = ungradable, must never enter a grading set
            for r in range(3):
                rows.append(dict(key=f"dg_{sp}_{g}_{r}", dataset="DDR", kind="grade", split=sp, seg_split="", grade=g, stem=f"{sp}{g}{r}", group=gid)); gid += 1
    for i in range(15):
        rows.append(dict(key=f"fg_{i}", dataset="FGADR", kind="grade", split="train", seg_split="", grade=i % 5, stem=str(i), group=gid)); gid += 1
    rows.append(dict(key="ds_x", dataset="DDR", kind="seg", split="test", seg_split="test", grade=-1, stem="x", group=gid))
    m = pd.DataFrame(rows); G = dict(zip(m.key, m.group))
    m.loc[m.key == "dg_train_0_0", "group"] = G["dg_val_0_0"]    # train duplicates a val photo -> train photo must go
    m.loc[m.key == "fg_3", "group"] = G["dg_test_1_0"]            # FGADR duplicates a DDR test photo -> must go
    m.loc[m.key == "dg_val_2_0", "group"] = G["ds_x"]             # val duplicates a SEGMENTATION-only test photo -> val photo must go
    m.loc[m.key == "dg_train_3_0", "seg_split"] = "val"           # grading-train photo that is a segmentation-val photo -> must go
    return m

def t_split_integrity():
    ms = master_split(_toy_meta())
    d = dict(zip(ms.key, ms.drop_reason))
    assert d["dg_train_0_0"] and d["fg_3"] and d["dg_val_2_0"] and d["dg_train_3_0"], d
    assert not d["dg_val_0_0"] and not d["dg_train_1_0"]
    for src in (["DDR"], ["DDR", "FGADR"]):
        sets = check_split_integrity(cohort_split(ms, src), str(src))
        assert (sets["val"].grade < 5).all() and (sets["test"].grade < 5).all()

def t_cohorts_identical_eval():
    ms = master_split(_toy_meta())
    a, b = cohort_split(ms, ["DDR"]), cohort_split(ms, ["DDR", "FGADR"])
    for sp in ["val", "test"]: assert set(a[a.final_split == sp].key) == set(b[b.final_split == sp].key)
    assert not (a.final_split.ne("") & a.dataset.eq("FGADR")).any()
    assert set(b[b.dataset == "FGADR"].final_split) <= {"train", ""}

def t_cache_checks():
    keys = ["dg_1", "fg_2"]; exp = cache_params()
    good = {**exp, "sources": ["DDR", "FGADR"], "keys": keys, "keys_sha": keys_sha(keys)}
    assert verify_cache(good, exp, ["DDR", "FGADR"], required_keys=keys) == []
    assert any("source" in p for p in verify_cache({**good, "sources": ["DDR"]}, exp, ["DDR", "FGADR"]))
    assert any("version" in p for p in verify_cache({**good, "version": "geom-v1"}, exp, ["DDR"]))
    assert any("not in the cache" in p for p in verify_cache(good, exp, ["DDR"], required_keys=keys + ["dg_9"]))
    assert verify_cache(None, exp, ["DDR"])

def t_augmentation():
    S = 128; yy, xx = np.mgrid[:S, :S]; disc = ((yy - S / 2) ** 2 + (xx - S / 2) ** 2 < (0.45 * S) ** 2)
    img = np.zeros((2, S, S, 3), np.uint8); img[:, disc] = (180, 90, 40)
    x = torch.from_numpy(img).to(DEVICE)
    a, b = prep(x, False), prep(x, False); assert torch.equal(a, b)                 # val/test deterministic
    torch.manual_seed(0); t = prep(x, True)
    assert t.shape == (2, 3, S, S) and torch.isfinite(t).all()
    rgb = (t.float().cpu() * STD + MEAN)
    assert rgb.min() > -1e-4 and rgb.max() < 1 + 1e-4                                  # valid RGB after de-normalising
    kept = ((rgb.amax(1) > 0.02).float().sum((1, 2)) / disc.sum()).numpy()
    assert (kept > 0.9).all(), kept                                                     # the retina is not cropped away

def t_config_reuse():
    import tempfile
    d = Path(tempfile.mkdtemp()) / "run"
    h = prepare_run(d, {"a": 1, "b": [1, 2]}); assert prepare_run(d, {"a": 1, "b": [1, 2]}) == h     # identical -> resume ok
    try: prepare_run(d, {"a": 2, "b": [1, 2]})
    except RuntimeError as e: assert "differs in ['a']" in str(e)
    else: raise AssertionError("a different config reused an old run")
    try: check_hash({"config_hash": "x"}, h, "result")
    except RuntimeError: pass
    else: raise AssertionError("stale result accepted")
    prepare_run(d, {"a": 2}, mode="reset"); assert any(p.name.startswith("run_archived_") for p in d.parent.iterdir())

for name, fn in [("1 QWK agrees with sklearn", t_qwk_agrees), ("2 negative regression scores", t_negative_scores),
                 ("3 invalid labels/predictions give clear errors", t_invalid_inputs), ("4 threshold tuning", t_tune_thresholds),
                 ("5 CE/reg/CORAL forward+backward finite", t_heads_forward_backward), ("6 CORAL cut-points ordered, P(y>k) monotone", t_coral_monotone),
                 ("7 gradient accumulation steps the last partial window", t_grad_accumulation), ("8 class weights", t_class_weights), ("15 float16 overflow is recomputed in float32", t_fp16_overflow_redo),
                 ("9 sampler reproducible + oversamples rare classes", t_sampler), ("10 split leakage rules", t_split_integrity),
                 ("11 DDR-only vs DDR+FGADR share val/test", t_cohorts_identical_eval), ("12 stale/incomplete cache refused", t_cache_checks),
                 ("13 augmentation sanity", t_augmentation), ("14 config mismatch blocks reuse", t_config_reuse),
                 ("16 hash candidates need vessel-pattern confirmation", t_duplicate_confirmation)]:
    _test(name, fn)
if DEVICE == "cuda": torch.cuda.empty_cache()
print(f"\nself-tests: {sum(r[1] == 'PASS' for r in TEST_REPORT)}/{len(TEST_REPORT)} passed")

# %% [markdown]
# ## 3. Load the data
# If a valid cache (matching signature) exists it is restored and raw loading is skipped. Otherwise FGADR and DDR are loaded and preprocessed. **Both** sources are always cached so the DDR-only and DDR+FGADR experiments share one cache and one master split.

# %%
MANIFEST, SIGNATURE = CACHE / "cache_meta.csv", CACHE / "cache_signature.json"
CACHE_TAR = OUT_DIR / f"cache_{PREPROC_VERSION}_s{CACHE_SIZE}.tar"

def restore_cache():
    if REBUILD_CACHE: return False
    if not MANIFEST.exists() and CACHE_TAR.exists():
        print("restoring the preprocessed cache from", CACHE_TAR, "(a few minutes) ...")
        with tarfile.open(CACHE_TAR) as t:
            try: t.extractall(CACHE, filter="data")
            except TypeError: t.extractall(CACHE)
    return MANIFEST.exists()

HAVE_CACHE = restore_cache()
RAW_AVAILABLE = False
if HAVE_CACHE:
    probs = verify_cache(json.load(open(SIGNATURE)) if SIGNATURE.exists() else None, cache_params(), CACHE_SOURCES, CACHE)
    if probs:
        raise RuntimeError("The preprocessing cache cannot be used:\n  - " + "\n  - ".join(probs) + "\nSet REBUILD_CACHE = True to rebuild it.")
    print("valid cache found -> raw loading skipped (sections 3.1-3.3)")
else:
    print("no usable cache -> loading raw data")

# %% [markdown]
# ### 3.1 FGADR
# All raw severity strings are printed. Unknown strings stop the notebook (they are never silently dropped).

# %%
SEVERITY_TO_GRADE = {"none": 0, "no_dr": 0, "no dr": 0, "normal": 0, "mild": 1, "moderate": 2,
                     "severe": 3, "proliferative": 4, "pdr": 4}
fg = pd.DataFrame(columns=["id", "src", "grade"])

def load_fgadr():
    if FGADR_ROOT_OVERRIDE:
        root = Path(FGADR_ROOT_OVERRIDE)
    else:
        src_root = Path(FGADR_DRIVE_DIR)
        assert src_root.exists(), (f"{src_root} not found. Open the shared FGADR link, choose 'Add shortcut to Drive' and set FGADR_DRIVE_DIR.")
        assert (src_root / "metadata.csv").exists(), "metadata.csv not found in the FGADR folder (it holds the severity labels)"
        meta_src = pd.read_csv(src_root / "metadata.csv", dtype=str)
        local = Path(FGADR_LOCAL_DIR); local.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_root / "metadata.csv", local / "metadata.csv")
        def cp(rel):
            s, d = src_root / rel, local / rel
            if d.exists() and d.stat().st_size == s.stat().st_size: return
            d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(s, d)
        with ThreadPoolExecutor(16) as ex:
            list(tqdm(ex.map(cp, meta_src["image_path"].tolist()), total=len(meta_src), desc="copy FGADR images"))
        root = local
    m = pd.read_csv(root / "metadata.csv", dtype=str)
    raw = m["severity"].astype(str).str.strip().str.lower()
    print("FGADR raw severity strings:", raw.value_counts().to_dict())
    unknown = sorted(set(raw) - set(SEVERITY_TO_GRADE))
    if unknown:
        raise ValueError(f"Unmapped FGADR severity values {unknown}: add them to SEVERITY_TO_GRADE after checking what they mean")
    out = pd.DataFrame({"id": m["sample_id"].astype(str), "src": [str(root / p) for p in m["image_path"]], "grade": raw.map(SEVERITY_TO_GRADE).astype(int)})
    missing = ~out.src.map(os.path.exists)
    if missing.any(): raise FileNotFoundError(f"{int(missing.sum())} FGADR images listed in metadata.csv are missing, e.g. {out.src[missing].tolist()[:3]}")
    return out

if not HAVE_CACHE and "FGADR" in CACHE_SOURCES:
    fg = load_fgadr()
    print("FGADR images:", len(fg), "| grades:", dict(sorted(Counter(fg.grade).items())))

# %% [markdown]
# ### 3.2 DDR from Hugging Face

# %%
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
SPLIT_NORM = {"train": "train", "training": "train", "valid": "val", "val": "val", "validation": "val",
              "test": "test", "tet": "test", "testing": "test"}
LESION_DIR_NAMES = {"ma", "he", "ex", "se", "microaneurysm", "microaneurysms", "hemorrhage", "hemorrhages",
                    "haemorrhage", "haemorrhages", "hardexudate", "hardexudates", "softexudate", "softexudates"}

def split_of(path):
    for part in reversed(Path(path).with_suffix("").parts):
        if part.lower() in SPLIT_NORM: return SPLIT_NORM[part.lower()]
    return None

def walk_images(root):
    out = []
    for dp, dns, fns in os.walk(root, followlinks=True):
        dns[:] = [d for d in dns if d not in {".cache", ".git"}]
        out += [Path(dp) / f for f in fns if Path(f).suffix.lower() in IMG_EXT]
    return out

ddr_grade_rows, ddr_seg_rows = [], []

def load_ddr():
    if DDR_ROOT_OVERRIDE:
        root = Path(DDR_ROOT_OVERRIDE)
    else:
        from huggingface_hub import snapshot_download
        patterns = ["DR_grading/*.txt", "DR_grading/valid/*", "DR_grading/test/*", "DR_grading/train/*", "lesion_segmentation/*", "README.md"]
        print("downloading DDR (the slow part; it resumes if interrupted) ...")
        snapshot_download(repo_id=DDR_REPO_ID, repo_type="dataset", local_dir=DDR_LOCAL_DIR, allow_patterns=patterns,
                          ignore_patterns=["*.tif", "*.tiff"], max_workers=16)
        root = Path(DDR_LOCAL_DIR)
    gdir = root / "DR_grading"
    files = walk_images(gdir)
    clash = [s for s, n in Counter(p.stem for p in files).items() if n > 1]
    if clash:
        raise ValueError(f"{len(clash)} DDR photo names occur in more than one folder (e.g. {clash[:3]}) - keys would collide")
    by_stem = {p.stem: p for p in files}
    rows, missing = [], Counter()
    for txt in sorted(gdir.glob("*.txt")):
        sp = SPLIT_NORM.get(txt.stem.lower())
        if sp is None: continue
        for line in txt.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) < 2: continue
            stem = Path(parts[0]).stem
            if stem in by_stem: rows.append(dict(stem=stem, split=sp, grade=int(parts[-1]), src=str(by_stem[stem])))
            else: missing[sp] += 1
    print("DDR grading photos on disk:", dict(Counter(r["split"] for r in rows)), "| labels without a photo:", dict(missing))
    if sum(missing.values()): raise FileNotFoundError(f"DDR labels without a photo: {dict(missing)} - the download is incomplete")
    segs = []
    for p in walk_images(root / "lesion_segmentation"):
        if p.parent.name.lower().replace("_", "").replace("-", "") in LESION_DIR_NAMES: continue
        sp = split_of(p)
        if sp: segs.append(dict(stem=p.stem, split=sp, src=str(p)))
    print("DDR lesion-segmentation photos:", dict(Counter(s["split"] for s in segs)))
    return rows, segs

if not HAVE_CACHE:
    ddr_grade_rows, ddr_seg_rows = load_ddr()

# %% [markdown]
# ### 3.3 Preprocess and cache every photo (one-off, resumable)
# FOV crop → black outside the FOV → 1024 px (area / Lanczos) → square pad → JPEG, plus QA metadata. Progress is saved every 500 photos. The cache is written with a signature and packed to Drive as one versioned `.tar`.

# %%
from joblib import Parallel, delayed

if not HAVE_CACHE:
    seg_split = {s["stem"]: s["split"] for s in ddr_seg_rows}
    rows = [dict(key=f"fg_{r.id}", dataset="FGADR", kind="grade", split="train", seg_split="", grade=r.grade, stem=r.id, src=r.src)
            for r in fg.itertuples()]
    for r in ddr_grade_rows:
        rows.append(dict(key=f"dg_{r['stem']}", dataset="DDR", kind="grade", split=r["split"], seg_split=seg_split.get(r["stem"], ""),
                         grade=r["grade"], stem=r["stem"], src=r["src"]))
    have = {r["stem"] for r in ddr_grade_rows}
    for s in ddr_seg_rows:
        if s["stem"] not in have:
            rows.append(dict(key=f"ds_{s['stem']}", dataset="DDR", kind="seg", split=s["split"], seg_split=s["split"], grade=-1, stem=s["stem"], src=s["src"]))
    meta = pd.DataFrame(rows)
    dup = meta.key[meta.key.duplicated()].unique()
    if len(dup):
        raise ValueError(f"{len(dup)} photo keys appear more than once (e.g. {list(dup[:3])}): a label file lists a photo twice or "
                         "in two splits. Fix this before training - duplicated keys would share one cached image.")
    print(meta.groupby(["dataset", "kind", "split"]).size().to_string())

    if REBUILD_CACHE:
        for f in CACHE.glob("*"): f.unlink()
    state_file = CACHE / "process_state.pkl"
    done = pickle.load(open(state_file, "rb")) if state_file.exists() else {}
    records = meta[["key", "src"]].to_dict("records")
    todo = [r for r in records if r["key"] not in done]
    print(f"{len(done)} already processed, {len(todo)} to do | workers: {PREP_WORKERS}")
    t0, chunk = time.time(), 500
    for i in range(0, len(todo), chunk):
        part = Parallel(n_jobs=PREP_WORKERS, backend="loky")(
            delayed(P.process_one)(r, CACHE_SIZE, str(CACHE), FOV_ERODE_FRAC, JPEG_QUALITY) for r in todo[i:i + chunk])
        done.update({o["key"]: o for o in part})
        pickle.dump(done, open(state_file, "wb"))
        el, n_done = time.time() - t0, min(i + chunk, len(todo))
        print(f"  {n_done}/{len(todo)}  {el/60:.1f} min elapsed, ~{el/n_done*(len(todo)-n_done)/60:.1f} min left")
    res = pd.DataFrame([done[r["key"]] for r in records])
    meta = meta.merge(res, on="key", how="left")
    bad = meta[meta.ok != True]
    print(f"unreadable / corrupt photos: {len(bad)}", bad[["key", "src", "error"]].head(10).to_dict("records"))
    meta.to_csv(CACHE / "unreadable_photos.csv", columns=["key", "dataset", "src", "error"], index=False) if len(bad) else None
    meta = meta[meta.ok == True].drop(columns=["src", "ok"]).reset_index(drop=True)
    meta.to_csv(MANIFEST, index=False)
    sig = {**cache_params(), "sources": sorted(set(meta.dataset)), "counts": meta.dataset.value_counts().to_dict(),
           "keys": sorted(meta.key), "keys_sha": keys_sha(meta.key), "n_unreadable": int(len(bad)), "built": time.strftime("%Y-%m-%d %H:%M"),
           "source_fingerprint": keys_sha(res.get("sha256", pd.Series(dtype=str)).dropna())}
    json.dump(sig, open(SIGNATURE, "w"), indent=1)
    probs = verify_cache(sig, cache_params(), CACHE_SOURCES, CACHE, required_keys=list(meta.key))
    if probs: raise RuntimeError("cache incomplete after building: " + "; ".join(probs))
    RAW_AVAILABLE = True
    if SAVE_CACHE_TO_DRIVE:
        print("packing the cache to", CACHE_TAR)
        with tarfile.open(CACHE_TAR, "w") as t:
            for f in tqdm(sorted(CACHE.glob("*.jpg")) + [MANIFEST, SIGNATURE], desc="tar"):
                t.add(f, arcname=f.name)
else:
    meta = pd.read_csv(MANIFEST, keep_default_na=False, dtype={c: str for c in ["key", "stem", "split", "seg_split", "phash", "sha256", "dataset", "kind"]})
    meta["grade"] = meta.grade.astype(int)

meta["split"] = meta["split"].astype(str); meta["seg_split"] = meta["seg_split"].astype(str).replace("nan", "")
meta["stem"] = meta["stem"].astype(str)
for c in ["fov_fallback"]:
    meta[c] = meta[c].astype(str).str.lower().isin(["true", "1"])
print(f"{len(meta)} cached photos | sources {sorted(set(meta.dataset))} | grade 5 (ungradable): "
      f"{dict(Counter(meta[(meta.kind == 'grade') & (meta.grade == 5)].split))}")

# %% [markdown]
# ## 4. Leakage control, master split and cohorts
# The master split is the same for every experiment; the cohort only decides whether FGADR training photos are used. Both cohort manifests are saved and their DDR val/test keys are checked to be identical.

# %%
DUP_FEAT_FILE = CACHE / f"dup_features_{PREPROC_VERSION}_{DUP_RULE['version']}_f32.npz"

def dup_features_for(keys):
    """Hashes + vessel thumbnails of the cached photos; computed once and stored next to the cache."""
    old = {}
    if DUP_FEAT_FILE.exists():
        z = np.load(DUP_FEAT_FILE)
        old = {k: (z["phash"][i], z["dhash"][i], z["thumb"][i]) for i, k in enumerate(z["keys"].astype(str))}
    todo = [k for k in keys if k not in old]
    if todo:
        print(f"duplicate-check features: {len(todo)} photos to do | workers: {PREP_WORKERS}")
        out = Parallel(n_jobs=PREP_WORKERS, backend="loky", batch_size=64)(
            delayed(P.dup_features)(str(CACHE / f"{k}.jpg")) for k in tqdm(todo, desc="duplicate features"))
        old.update(zip(todo, out)); ks = list(old)
        np.savez(DUP_FEAT_FILE, keys=np.array(ks), phash=np.stack([old[k][0] for k in ks]), dhash=np.stack([old[k][1] for k in ks]),
                 thumb=np.stack([old[k][2] for k in ks]).astype(np.float32))
    return (np.stack([old[k][0] for k in keys]), np.stack([old[k][1] for k in keys]),
            np.stack([old[k][2] for k in keys]).astype(np.float32))

meta["group"], dup_report, dup_cand = build_groups(meta, *dup_features_for(list(meta.key)))
print("duplicate links:", dup_report)
if dup_report["largest_group"] > 20:
    print("WARNING: a very large duplicate group - check the pairs below before trusting the split.")
dup_cand = dup_cand.assign(key_a=meta.key.values[dup_cand.i.astype(int)], key_b=meta.key.values[dup_cand.j.astype(int)],
                           split_a=(meta.dataset + "_" + meta.split).values[dup_cand.i.astype(int)],
                           split_b=(meta.dataset + "_" + meta.split).values[dup_cand.j.astype(int)]).drop(columns=["i", "j"])
dup_cand.to_csv(OUT_DIR / "duplicate_candidates.csv", index=False)
print("confirmed near-duplicates by split pair:",
      dup_cand[dup_cand.confirmed].groupby(["split_a", "split_b"]).size().to_dict() or "none")

def _show_pairs(df, title, n=4):
    if not len(df): print("no pairs to show:", title); return
    df = df.head(n); fig, ax = plt.subplots(len(df), 2, figsize=(5, 2.5 * len(df)), squeeze=False)
    for k, r in enumerate(df.itertuples()):
        for j, (key, sp) in enumerate([(r.key_a, r.split_a), (r.key_b, r.split_b)]):
            ax[k, j].imshow(cv2.cvtColor(cv2.imread(str(CACHE / f"{key}.jpg"), cv2.IMREAD_REDUCED_COLOR_4), cv2.COLOR_BGR2RGB))
            ax[k, j].set_title(f"{sp}: {key}\npH={r.phash_dist} dH={r.dhash_dist} corr={r.thumb_corr:.3f}", fontsize=7); ax[k, j].axis("off")
    fig.suptitle(title, fontsize=9); plt.tight_layout(); plt.savefig(OUT_DIR / f"dup_{title.split()[0]}.png", dpi=80); plt.show()

_c = dup_cand[dup_cand.confirmed & (dup_cand.split_a != dup_cand.split_b)].sort_values("thumb_corr")
_show_pairs(_c, "confirmed duplicates across splits (lowest correlation first - always inspect these)")
_show_pairs(dup_cand[~dup_cand.confirmed].sort_values("thumb_corr", ascending=False),
            "rejected candidates (highest correlation first - sanity check)", n=3)
master = master_split(meta)
MASTER_SHA = keys_sha([f"{k}|{s}|{d}" for k, s, d in zip(master.key, master.master_split, master.drop_reason)])[:10]
master.to_csv(OUT_DIR / f"master_splits_{MASTER_SHA}.csv", index=False)
print("dropped to prevent leakage:")
print(master[master.drop_reason != ""].groupby(["dataset", "split", "drop_reason"]).size().to_string() or "  none")
print("groups that lost a photo:", master.loc[master.drop_reason != "", "group"].nunique())

cohorts = {}
for name, src in {"DDR": ["DDR"], "DDR+FGADR": ["DDR", "FGADR"]}.items():
    if set(src) <= set(meta.dataset):
        c = cohort_split(master, src); check_split_integrity(c, name); cohorts[name] = c
        c[["key", "dataset", "grade", "group", "drop_reason", "master_split", "final_split"]].to_csv(OUT_DIR / f"cohort_{name}_{MASTER_SHA}.csv", index=False)
if len(cohorts) == 2:
    for sp in ["val", "test"]:
        a, b = (set(cohorts[n].loc[cohorts[n].final_split == sp, "key"]) for n in cohorts)
        assert a == b, f"DDR {sp} keys differ between cohorts"
    print("DDR-only and DDR+FGADR use identical DDR validation and test images.")

splits = cohorts[COHORT]
SETS = check_split_integrity(splits, COHORT)
SETS = {sp: d.reset_index(drop=True) for sp, d in SETS.items()}
counts_tab = splits[splits.final_split != ""].groupby(["dataset", "final_split", "grade"]).size().unstack(fill_value=0)
print(f"\nFinal counts for cohort {COHORT} (after all filters):"); display(counts_tab)

if DRY_RUN:
    for sp, k in DRY_SIZES.items():
        d = SETS[sp]
        SETS[sp] = pd.concat([x.sample(min(len(x), max(2, k // 5)), random_state=0) for _, x in d.groupby("grade")]).reset_index(drop=True)

cnt = SETS["train"].grade.value_counts().reindex(range(K), fill_value=0).values.astype(float)
if IMBALANCE != "none" and (cnt == 0).any():
    raise ValueError(f"training grades with no images: {np.where(cnt == 0)[0].tolist()}")
CLASS_W = compute_class_weights(cnt, CLASS_WEIGHT_POWER) if (cnt > 0).all() else np.ones(K)
print("train counts      :", cnt.astype(int))
print("class weights     :", np.round(CLASS_W, 3), "(used only when IMBALANCE='weights')")
print("sampling share    :", np.round(expected_sampling(cnt, CLASS_WEIGHT_POWER) if (cnt > 0).all() else cnt / cnt.sum(), 3), "(IMBALANCE='sampler')")
print("natural share     :", np.round(cnt / cnt.sum(), 3))

SPLIT_SHA = keys_sha([f"{sp}|{k}" for sp, d in SETS.items() for k in d.key])[:10]
EXP_CFG = dict(cohort=COHORT, train_sources=sorted(TRAIN_SOURCES), imbalance=IMBALANCE, class_weight_power=CLASS_WEIGHT_POWER,
               backbone=BACKBONE, pretrained=PRETRAINED, profile=PROFILE, train_size=TRAIN_SIZE, batch=BATCH, accum=ACCUM,
               epochs=EPOCHS, patience=PATIENCE, lr=LR, head_lr_mult=HEAD_LR_MULT, weight_decay=WEIGHT_DECAY, warmup_epochs=WARMUP_EPOCHS,
               ema_decay=EMA_DECAY, drop=DROP, grad_clip=GRAD_CLIP, color_mode=COLOR_MODE, aug=AUG, preproc_version=PREPROC_VERSION,
               cache_size=CACHE_SIZE, dup_rule=DUP_RULE, split_sha=SPLIT_SHA, dry_run=DRY_RUN,
               head_version="fp32-head; coral ordered softplus cut-points v1", amp=USE_AMP, amp_dtype=str(AMP_DTYPE) if USE_AMP else "none")
EXP_HASH = fingerprint(EXP_CFG)
EXP_ID = f"{COHORT}_{IMBALANCE}{CLASS_WEIGHT_POWER if IMBALANCE != 'none' else ''}_{TRAIN_SIZE}px_{COLOR_MODE}_{AUG['version']}_{PREPROC_VERSION}" + ("_dry" if DRY_RUN else "") + f"_{EXP_HASH}"
EXP_DIR = OUT_DIR / "experiments" / EXP_ID
RES_DIR = EXP_DIR / "results"; RES_DIR.mkdir(parents=True, exist_ok=True)
json.dump({**EXP_CFG, "exp_hash": EXP_HASH, "grad_ckpt": GRAD_CKPT, "train_counts": cnt.tolist(), "class_weights": CLASS_W.tolist()}, open(EXP_DIR / "experiment.json", "w"), indent=1, default=str)
print("\nexperiment:", EXP_ID, "->", EXP_DIR)

fig, ax = plt.subplots(figsize=(8, 3.2))
for j, sp in enumerate(["train", "val", "test"]):
    vc = SETS[sp].grade.value_counts(normalize=True).reindex(range(5), fill_value=0)
    ax.bar(np.arange(5) + (j - 1) * 0.27, vc.values, 0.27, label=f"{sp} (n={len(SETS[sp])})")
ax.set_xticks(range(5)); ax.set_xticklabels([GRADE_NAMES[i].split(" ", 1)[1] for i in range(5)])
ax.set_title(f"grade distribution per split ({COHORT})"); ax.legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 5. Preprocessing QA and domain-shift checks
# Same geometry for DDR and FGADR does **not** prove that the two sources look alike. This section measures it. Statistics are computed **inside the retina** (the black padding is excluded). Stages: `raw` (original photo, only when the raw files are available in this session), `geometry` (cached 1024 px image), `colour` (after `COLOR_MODE`). Nothing here changes the data; it is evidence for the report.
# ### 5.1 FOV detection failures

# %%
QA_DIR = OUT_DIR / "qa" / PREPROC_VERSION; QA_DIR.mkdir(parents=True, exist_ok=True)
fov_tab = meta.groupby("dataset").agg(photos=("key", "size"), fov_fallback=("fov_fallback", "sum"),
                                       fov_frac_raw_median=("fov_frac_raw", "median"), fov_frac_proc_median=("fov_frac_proc", "median"))
fov_tab["fallback_%"] = (fov_tab.fov_fallback / fov_tab.photos * 100).round(2)
display(fov_tab); fov_tab.to_csv(QA_DIR / "fov_failures.csv")
fb = meta[meta.fov_fallback]
if len(fb):
    show = fb.head(24)
    fig, axes = plt.subplots(math.ceil(len(show) / 6), 6, figsize=(18, 3 * math.ceil(len(show) / 6)), squeeze=False)
    for ax, r in zip(axes.flat, show.itertuples()):
        ax.imshow(cv2.cvtColor(cv2.imread(str(CACHE / f"{r.key}.jpg"), cv2.IMREAD_REDUCED_COLOR_4), cv2.COLOR_BGR2RGB)); ax.set_title(f"{r.key} g{r.grade}", fontsize=8)
    for ax in axes.flat: ax.axis("off")
    plt.suptitle(f"all FOV fallbacks (first {len(show)} of {len(fb)}) - check for crop damage"); plt.tight_layout(); plt.savefig(QA_DIR / "fov_fallbacks.png", dpi=90); plt.show()
else:
    print("no FOV fallbacks")
fig, axes = plt.subplots(1, 3, figsize=(15, 3.2))
for ds, g in meta.groupby("dataset"):
    axes[0].hist(g.fov_frac_raw, bins=40, alpha=0.5, label=ds); axes[1].hist(g.raw_w, bins=40, alpha=0.5, label=ds); axes[2].hist(g.scaled_h, bins=40, alpha=0.5, label=ds)
for a, t in zip(axes, ["FOV fraction of the raw photo", "raw width (px)", "retina height after scaling (px)"]): a.set_title(t); a.legend()
plt.tight_layout(); plt.savefig(QA_DIR / "fov_geometry.png", dpi=100); plt.show()

# %% [markdown]
# ### 5.2 Colour, brightness and sharpness before / after processing (sample, stratified by grade)

# %%
def fov_stats(rgb, fov):
    f = fov.astype(bool)
    if not f.any(): return {}
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB); hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV); grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    L = lab[..., 0][f].astype(np.float32) * 100 / 255
    out = {f"mean_{c}": float(rgb[..., i][f].mean()) for i, c in enumerate("RGB")}
    out.update({f"std_{c}": float(rgb[..., i][f].std()) for i, c in enumerate("RGB")})
    out.update(L_mean=float(L.mean()), L_p5=float(np.percentile(L, 5)), L_p50=float(np.percentile(L, 50)), L_p95=float(np.percentile(L, 95)),
               a_mean=float(lab[..., 1][f].mean()) - 128, b_mean=float(lab[..., 2][f].mean()) - 128,
               hue_mean=float(hsv[..., 0][f].mean()), sat_mean=float(hsv[..., 1][f].mean()),
               dark_frac=float((L < 5).mean()), bright_frac=float((L > 95).mean()),
               sharpness=float(cv2.Laplacian(grey, cv2.CV_32F)[f].var()), fov_frac=float(f.mean()))
    return out

def qa_sample(n_per_ds, seed=0):
    g = meta[(meta.kind == "grade") & meta.grade.between(0, 4)]
    parts = []
    for ds, d in g.groupby("dataset"):
        per = max(1, n_per_ds // d.grade.nunique())
        parts.append(pd.concat([x.sample(min(len(x), per), random_state=seed) for _, x in d.groupby("grade")]))
    return pd.concat(parts).reset_index(drop=True)

qa = qa_sample(QA_SAMPLE_PER_DATASET if not DRY_RUN else 20)
def qa_one(r):
    rows = []
    geo = cv2.cvtColor(cv2.imread(str(CACHE / f"{r['key']}.jpg"), cv2.IMREAD_REDUCED_COLOR_2), cv2.COLOR_BGR2RGB)
    fov = geo.max(axis=2) > 6
    rows.append(dict(key=r["key"], dataset=r["dataset"], grade=r["grade"], stage="geometry", **fov_stats(geo, fov)))
    col = P.color_transform(geo, COLOR_MODE)
    rows.append(dict(key=r["key"], dataset=r["dataset"], grade=r["grade"], stage=f"colour ({COLOR_MODE})", **fov_stats(col, fov)))
    if RAW_AVAILABLE and r.get("src_raw") and os.path.exists(r["src_raw"]):
        raw = cv2.imread(r["src_raw"], cv2.IMREAD_REDUCED_COLOR_2)
        _, f_raw, _ = P.find_fov(raw)
        rows.append(dict(key=r["key"], dataset=r["dataset"], grade=r["grade"], stage="raw", **fov_stats(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB), f_raw)))
    return rows
src_lookup = {}
if RAW_AVAILABLE:
    src_lookup.update({f"fg_{r.id}": r.src for r in fg.itertuples()}); src_lookup.update({f"dg_{r['stem']}": r["src"] for r in ddr_grade_rows})
qa_rows = Parallel(n_jobs=os.cpu_count() or 1, backend="threading")(delayed(qa_one)({**r, "src_raw": src_lookup.get(r["key"])}) for r in qa.to_dict("records"))
qa_df = pd.DataFrame([x for rs in qa_rows for x in rs]); qa_df.to_csv(QA_DIR / f"colour_stats_{COLOR_MODE}.csv", index=False)
FEATS = ["mean_R", "mean_G", "mean_B", "L_mean", "L_p5", "L_p95", "a_mean", "b_mean", "sat_mean", "hue_mean", "dark_frac", "bright_frac", "sharpness"]
summ = qa_df.groupby(["stage", "dataset"])[FEATS].median().round(3); display(summ)

smd_rows = []
for st, d in qa_df.groupby("stage"):
    a, b = d[d.dataset == "DDR"], d[d.dataset == "FGADR"]
    if len(a) and len(b):
        for f in FEATS:
            smd = (b[f].mean() - a[f].mean()) / np.sqrt((a[f].var() + b[f].var()) / 2 + 1e-12)
            smd_rows.append(dict(stage=st, feature=f, SMD_FGADR_minus_DDR=round(smd, 2), shift="large" if abs(smd) > 0.8 else "moderate" if abs(smd) > 0.5 else "small"))
smd_tab = pd.DataFrame(smd_rows)
if len(smd_tab):
    display(smd_tab.pivot(index="feature", columns="stage", values="SMD_FGADR_minus_DDR")); smd_tab.to_csv(QA_DIR / f"domain_shift_smd_{COLOR_MODE}.csv", index=False)
    print("SMD = standardised mean difference FGADR vs DDR; |SMD| > 0.8 = large. Equal pipelines do not guarantee equal distributions.")

stages = list(qa_df.stage.unique())
fig, axes = plt.subplots(1, 5, figsize=(22, 3.6))
for ax, f in zip(axes, ["L_mean", "mean_R", "sat_mean", "L_p95", "sharpness"]):
    data, labels = [], []
    for st in stages:
        for ds in sorted(qa_df.dataset.unique()):
            data.append(qa_df[(qa_df.stage == st) & (qa_df.dataset == ds)][f].dropna().values); labels.append(f"{ds}\n{st.split(' ')[0]}")
    ax.boxplot(data, showfliers=False); ax.set_xticks(range(1, len(labels) + 1)); ax.set_xticklabels(labels, fontsize=7); ax.set_title(f)
plt.tight_layout(); plt.savefig(QA_DIR / f"qa_boxplots_{COLOR_MODE}.png", dpi=100); plt.show()

# %% [markdown]
# ### 5.3 Montage: raw → geometry → colour, by dataset and grade
# Look for crop damage, lost retina, artificial colours, or lesions erased by the colour transform.

# %%
ex = qa.groupby(["dataset", "grade"]).head(1)
cols = (["raw"] if RAW_AVAILABLE else []) + ["geometry", f"colour ({COLOR_MODE})"]
fig, axes = plt.subplots(len(cols), len(ex), figsize=(2.6 * len(ex), 2.7 * len(cols)), squeeze=False)
for j, r in enumerate(ex.itertuples()):
    geo = cv2.cvtColor(cv2.imread(str(CACHE / f"{r.key}.jpg"), cv2.IMREAD_REDUCED_COLOR_4), cv2.COLOR_BGR2RGB)
    ims = ([cv2.cvtColor(cv2.imread(src_lookup[r.key], cv2.IMREAD_REDUCED_COLOR_8), cv2.COLOR_BGR2RGB)] if RAW_AVAILABLE and r.key in src_lookup else ([None] if RAW_AVAILABLE else [])) \
          + [geo, P.color_transform(geo, COLOR_MODE)]
    for i, im in enumerate(ims):
        if im is not None: axes[i, j].imshow(im)
        axes[i, j].set_title(f"{r.dataset} g{r.grade}\n{cols[i]}", fontsize=7); axes[i, j].axis("off")
plt.tight_layout(); plt.savefig(QA_DIR / f"montage_{COLOR_MODE}.png", dpi=90); plt.show()

# %% [markdown]
# ### 5.4 Optional diagnostic: can simple image statistics tell DDR from FGADR?
# A logistic regression on the colour-stage statistics, with the same number of DDR and FGADR images **per grade** (so it cannot just learn the different grade mix). AUC ≈ 0.5 only means *this* classifier could not separate the sources; it does not prove that no domain shift exists. AUC near 1 means the sources are still easy to tell apart.

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
for st in [s for s in stages if s != "raw"]:
    d = qa_df[qa_df.stage == st].dropna(subset=FEATS)
    bal = []
    for g, x in d.groupby("grade"):
        a, b = x[x.dataset == "DDR"], x[x.dataset == "FGADR"]; n = min(len(a), len(b))
        if n: bal += [a.sample(n, random_state=0), b.sample(n, random_state=0)]
    if not bal or len(pd.concat(bal)) < 20: print(st, ": not enough grade-matched images for the domain classifier"); continue
    bal = pd.concat(bal)
    auc = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), bal[FEATS].values, (bal.dataset == "FGADR").values,
                          cv=5, scoring="roc_auc")
    print(f"{st:20s}: DDR-vs-FGADR AUC = {auc.mean():.3f} ± {auc.std():.3f} on {len(bal)} grade-matched images")

# %% [markdown]
# ### 5.5 Augmentation montage (training transform, several draws per source and grade)
# The circular retina must stay inside the frame; lesions must remain visible.

# %%
ex_keys = SETS["train"].groupby(["dataset", "grade"]).head(1).reset_index(drop=True)
_dl, _ = make_loader(ex_keys, train=False)
_x = torch.cat([b[0] for b in _dl])                     # all examples (one batch may be smaller than the number of examples)
_den = lambda t: (t.float().cpu() * STD + MEAN).clamp(0, 1).permute(0, 2, 3, 1).numpy()
n_draws = 3
fig, axes = plt.subplots(1 + n_draws, len(ex_keys), figsize=(2.6 * len(ex_keys), 2.7 * (1 + n_draws)), squeeze=False)
for j in range(len(ex_keys)):
    axes[0, j].imshow(_x[j].numpy()); axes[0, j].set_title(f"{ex_keys.dataset[j]} g{ex_keys.grade[j]}\ninput", fontsize=7)
for i in range(n_draws):
    a = _den(prep(_x.to(DEVICE), True))
    for j in range(len(ex_keys)): axes[1 + i, j].imshow(a[j]); axes[1 + i, j].set_title(f"augmented #{i+1}", fontsize=7)
for a in axes.flat: a.axis("off")
plt.tight_layout(); plt.savefig(QA_DIR / f"augmentation_{AUG['version']}.png", dpi=80); plt.show()
del _dl, _x

# %% [markdown]
# ## 6. Training and evaluation code
# `fit(loss, seed)` trains one run, evaluates the **EMA weights** on DDR validation after every epoch, keeps the best checkpoint by validation QWK (cut-points tuned on validation), stops early after `PATIENCE` epochs without improvement, and saves `last.pt` (with all RNG states) every epoch so a disconnected run resumes — but only if the configuration hash matches.

# %%
def run_dir(loss, seed): return EXP_DIR / "runs" / f"{loss}_s{seed}"
def run_cfg(loss, seed): return {**EXP_CFG, "exp_hash": EXP_HASH, "loss": loss, "seed": seed}

def build_model(loss, pretrained, grad_ckpt):
    m = GradeNet(BACKBONE, loss, pretrained=pretrained, drop=DROP, grad_ckpt=grad_ckpt).to(DEVICE)
    return m.to(memory_format=torch.channels_last) if DEVICE == "cuda" else m

@torch.no_grad()
def predict_repr(model, df, head, views=((),)):
    """-> (representation [N,...], y). `views`: flip dims to average (() = original)."""
    model.eval(); reps, ys = [], []
    for x, y in tqdm(make_loader(df, train=False)[0], desc=f"predict ({len(df)})", leave=False):
        x = prep(x.to(DEVICE, non_blocking=True), False)
        with torch.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
            r = torch.stack([to_repr(model(x.flip(d) if d else x), head) for d in views]).mean(0)
        if USE_AMP and not torch.isfinite(r).all():                       # half-precision overflow: redo this batch in float32
            r = torch.stack([to_repr(model(x.flip(d) if d else x), head) for d in views]).mean(0)
        reps.append(r.float().cpu()); ys.append(y)
    rep = torch.cat(reps).numpy(); check_scores(rep, f"predict_repr({head}, {len(df)} images)")
    return rep, torch.cat(ys).numpy()

def _rng_state(gen):
    return dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, gen=gen.get_state() if gen is not None else None)
def _set_rng_state(s, gen):
    # RNG states must be CPU ByteTensors (torch.load(map_location=cuda) moves them to the GPU)
    random.setstate(s["py"]); np.random.set_state(s["np"]); torch.set_rng_state(s["torch"].cpu())
    if s.get("cuda") is not None and torch.cuda.is_available(): torch.cuda.set_rng_state_all([t.cpu() for t in s["cuda"]])
    if gen is not None and s.get("gen") is not None: gen.set_state(s["gen"].cpu())

def fit(loss, seed):
    run = run_dir(loss, seed); cfg = run_cfg(loss, seed)
    h = prepare_run(run, cfg, RUN_MODE)
    if (run / "result.json").exists():
        r = json.load(open(run / "result.json")); check_hash(r, h, run / "result.json")
        print(f"[{loss} seed {seed}] already finished (same config {h}):", {k: round(v, 4) for k, v in r.items() if isinstance(v, float)}); return r
    seed_everything(seed)
    tr, va = SETS["train"], SETS["val"]
    dl, gen = make_loader(tr, train=True, seed=seed)
    model = build_model(loss, PRETRAINED, GRAD_CKPT); ema = EMA(model, EMA_DECAY)
    groups = []
    for is_head in (False, True):
        for decay in (True, False):
            ps = [p for n_, p in model.named_parameters() if n_.startswith(HEAD_PARAM_PREFIXES) == is_head and (p.ndim > 1) == decay]
            if ps: groups.append(dict(params=ps, lr=LR * (HEAD_LR_MULT if is_head else 1), weight_decay=WEIGHT_DECAY if decay else 0.0))
    opt = torch.optim.AdamW(groups)
    spe = steps_per_epoch(len(dl), ACCUM); total, warm = EPOCHS * spe, max(1, WARMUP_EPOCHS * spe)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP and AMP_DTYPE == torch.float16)   # bfloat16 needs no loss scaling
    cw = torch.as_tensor(CLASS_W, dtype=torch.float32, device=DEVICE) if IMBALANCE == "weights" else None
    start, best, bad, hist = 0, -1.0, 0, []
    if (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=DEVICE, weights_only=False); check_hash(ck, h, run / "last.pt")
        model.load_state_dict(ck["model"]); ema.module.load_state_dict(ck["ema"]); ema.n = ck["ema_n"]
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"]); _set_rng_state(ck["rng"], gen)
        start, best, bad, hist = ck["epoch"] + 1, ck["best"], ck["bad"], ck["hist"]
        print(f"[{loss} seed {seed}] resuming after epoch {start} (config {h})")
    print(f"[{loss} seed {seed}] {len(tr)} train / {len(va)} val | {len(dl)} batches, {spe} optimiser steps per epoch | imbalance={IMBALANCE}")
    for epoch in range(start, EPOCHS):
        t0 = time.time()
        tr_stats = train_one_epoch(model, dl, opt, sched, scaler, ema, loss, cw, ACCUM, ctx=f"{loss} s{seed} epoch {epoch+1}/{EPOCHS}")
        rep, yv = predict_repr(ema.module, va, loss)
        score, pred = decode(rep, loss)
        th = tune_thresholds(score, yv); q_nat, q_tun = qwk(yv, pred), qwk(yv, apply_thresholds(score, th))
        mf1 = f1_score(yv, apply_thresholds(score, th), labels=range(5), average="macro", zero_division=0)
        seen = np.array(tr_stats["seen"]);
        hist.append(dict(epoch=epoch + 1, train_loss=tr_stats["loss"], steps=tr_stats["steps"], skipped_steps=tr_stats["skipped"], fp32_redo=tr_stats["fp32_redo"],
                         sampled_share=(seen / max(seen.sum(), 1)).round(4).tolist(), val_qwk_natural=q_nat, val_qwk_tuned=q_tun,
                         val_macro_f1=mf1, lr=opt.param_groups[0]["lr"], minutes=(time.time() - t0) / 60))
        print(f"  epoch {epoch+1:2d}  loss {tr_stats['loss']:.4f} | val QWK natural {q_nat:.4f} tuned {q_tun:.4f} | macro-F1 {mf1:.3f} | "
              f"sampled {np.round(seen / max(seen.sum(), 1), 2).tolist()} | skipped steps {tr_stats['skipped']} | fp32 redo {tr_stats['fp32_redo']} | {(time.time()-t0)/60:.1f} min")
        if q_tun > best:
            best, bad = q_tun, 0
            torch.save(dict(ema=ema.module.state_dict(), epoch=epoch + 1, thresholds=th, val_qwk_tuned=q_tun, config_hash=h), run / "best.pt")
        else:
            bad += 1
        torch.save(dict(model=model.state_dict(), ema=ema.module.state_dict(), ema_n=ema.n, opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=epoch, best=best, bad=bad, hist=hist, rng=_rng_state(gen), config_hash=h), run / "last.pt")
        json.dump(hist, open(run / "history.json", "w"), indent=1)
        if bad >= PATIENCE:
            print(f"  early stop: no validation improvement for {PATIENCE} epochs"); break
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False); check_hash(ck, h, run / "best.pt")
    be = ck["epoch"]
    res = dict(loss=loss, seed=seed, best_epoch=be, val_qwk_tuned=ck["val_qwk_tuned"],
               val_qwk_natural=[x["val_qwk_natural"] for x in hist if x["epoch"] == be][0], thresholds=ck["thresholds"], config_hash=h)
    json.dump(res, open(run / "result.json", "w"), indent=1)
    (run / "last.pt").unlink(missing_ok=True)
    del model, ema, opt, dl; torch.cuda.empty_cache()
    print(f"[{loss} seed {seed}] done. best epoch {be}, val QWK tuned {res['val_qwk_tuned']:.4f} / natural {res['val_qwk_natural']:.4f}")
    return res

def load_run_model(loss, seed):
    run = run_dir(loss, seed); h = fingerprint(run_cfg(loss, seed))
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False); check_hash(ck, h, run / "best.pt")
    m = build_model(loss, pretrained=False, grad_ckpt=False); m.load_state_dict(ck["ema"]); return m.eval(), ck["thresholds"]

def get_preds(loss, seed, split, views_name="none"):
    """cached per run (keyed by config hash + TTA views)."""
    run = run_dir(loss, seed); h = fingerprint(run_cfg(loss, seed))
    f = run / f"preds_{split}_{views_name}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        if str(z["config_hash"]) == h and list(z["keys"]) == list(SETS[split].key): return z["rep"], z["y"]
        print("ignoring stale prediction file", f)
    model, _ = load_run_model(loss, seed)
    rep, y = predict_repr(model, SETS[split], loss, views=TTA_CANDIDATES[views_name])
    np.savez(f, rep=rep, y=y, keys=np.array(SETS[split].key), config_hash=h); del model; torch.cuda.empty_cache()
    return rep, y

# %% [markdown]
# ## 7. Stage A — choose the grading loss (validation only)
# One seed per loss. The winner is chosen by **validation QWK with tuned cut-points** and then frozen (`FORCE_LOSS`) for the data-source and imbalance experiments, B2 and all multi-task runs. Training-loss values are **not** comparable across CE, Smooth-L1 and CORAL. With `RUN_STAGE_A = False` only `FORCE_LOSS` is trained.

# %%
STAGE_LOSSES = LOSSES if RUN_STAGE_A else [FORCE_LOSS]
stageA = {}
for loss in STAGE_LOSSES:
    stageA[loss] = fit(loss, SEEDS[0])
tabA = pd.DataFrame([{k: stageA[l][k] for k in ["loss", "best_epoch", "val_qwk_natural", "val_qwk_tuned"]} for l in STAGE_LOSSES]).set_index("loss")
display(tabA.round(4))
WINNER = FORCE_LOSS or tabA.val_qwk_tuned.idxmax()
json.dump(dict(winner=WINNER, table=tabA.round(5).to_dict(), selected_on="validation QWK with tuned cut-points", exp_id=EXP_ID, stage_a=RUN_STAGE_A),
          open(RES_DIR / "winner.json", "w"), indent=1)
print(f"==> grading loss: {WINNER}" + ("   (chosen on validation)" if RUN_STAGE_A and not FORCE_LOSS else "   (forced)"))
fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
for l in STAGE_LOSSES:
    hh = pd.DataFrame(json.load(open(run_dir(l, SEEDS[0]) / "history.json")))
    axes[0].plot(hh.epoch, hh.train_loss, label=l); axes[1].plot(hh.epoch, hh.val_qwk_tuned, marker="o", label=l)
axes[0].set_title("training loss (NOT comparable across losses)"); axes[1].set_title("validation QWK (tuned cut-points)")
for a in axes: a.set_xlabel("epoch"); a.legend()
plt.tight_layout(); plt.savefig(RES_DIR / "stageA_curves.png", dpi=130); plt.show()

# %% [markdown]
# ## 8. Stage B — three seeds of the winning loss
# The seed-`SEEDS[0]` run of Stage A is re-used (same config hash). Differences between models are reported as mean ± std over the seeds.

# %%
runsB = {s: fit(WINNER, s) for s in SEEDS}
print(pd.DataFrame(runsB).T[["best_epoch", "val_qwk_natural", "val_qwk_tuned"]].astype(float).round(4))

# %% [markdown]
# ## 9. Test results (DDR test, never used for any decision)
# Thresholds come from each run's own **validation** predictions. "natural" = the loss's built-in rule; "tuned" = validation-tuned cut-points (the reported default). Note: the tuned **validation** QWK above is optimistic because the cut-points were tuned on the same images; the test numbers here are the unbiased estimate. Ungradable photos are excluded.

# %%
def eval_run(loss, seed, split="test", views_name="none", rep_override=None, th=None):
    rep, y = (rep_override, SETS[split].grade.values) if rep_override is not None else get_preds(loss, seed, split, views_name)
    score, nat = decode(rep, loss)
    if th is None: th = json.load(open(run_dir(loss, seed) / "result.json"))["thresholds"]
    tun = apply_thresholds(score, th)
    return dict(natural=grading_metrics(y, nat, score), tuned=grading_metrics(y, tun, score), y=y, pred_nat=nat, pred_tuned=tun, score=score)

rows = []
for l in STAGE_LOSSES:
    r = eval_run(l, SEEDS[0])
    for rule in ["natural", "tuned"]:
        m = r[rule]; lo, hi = bootstrap_ci(r["y"], r["pred_nat" if rule == "natural" else "pred_tuned"])
        rows.append(dict(loss=l + (" *" if l == WINNER else ""), rule=rule, QWK=m["qwk"], CI_lo=lo, CI_hi=hi, macroF1=m["macro_f1"], acc=m["acc"], MAE=m["mae"],
                         ref_sens=m["ref_sens"], ref_spec=m["ref_spec"], ref_AUC=m.get("ref_auc", np.nan)))
tabT = pd.DataFrame(rows); display(tabT.round(4)); tabT.to_csv(RES_DIR / "test_loss_comparison.csv", index=False)
print("* = loss selected on validation (reporting only; the choice was not made on test)")

# %%
per_seed = {s: eval_run(WINNER, s) for s in SEEDS}
def col(rule, k): return np.array([per_seed[s][rule].get(k, np.nan) for s in SEEDS], dtype=float)
sd = lambda a: a.std(ddof=1) if len(a) > 1 else 0.0
tabB = pd.DataFrame([dict(rule=r, **{k: f"{col(r, k).mean():.4f} ± {sd(col(r, k)):.4f}" for k in ["qwk", "macro_f1", "acc", "mae", "ref_sens", "ref_spec", "ref_auc"]})
                     for r in ["natural", "tuned"]]).set_index("rule")
display(tabB); tabB.to_csv(RES_DIR / "B1_test_3seeds.csv")
rec = np.array([per_seed[s]["tuned"]["recall"] for s in SEEDS])
print("per-class recall (tuned), mean ± std over seeds:")
print(pd.DataFrame({"grade": [GRADE_NAMES[i] for i in range(5)], "recall": [f"{rec[:, i].mean():.3f} ± {sd(rec[:, i]):.3f}" for i in range(5)]}).to_string(index=False))
print("\nbootstrap 95% CI of test QWK (tuned), per seed:",
      {s: tuple(round(v, 4) for v in bootstrap_ci(per_seed[s]["y"], per_seed[s]["pred_tuned"])) for s in SEEDS})
json.dump(dict(exp_id=EXP_ID, winner=WINNER, seeds=SEEDS, train_size=TRAIN_SIZE, cohort=COHORT, imbalance=IMBALANCE, test_n=len(SETS["test"]),
               per_seed={str(s): {r: per_seed[s][r] for r in ["natural", "tuned"]} for s in SEEDS}),
          open(RES_DIR / "B1_test_results.json", "w"), indent=1, default=float)

# %%
r0 = per_seed[SEEDS[0]]
cm = np.array(r0["tuned"]["cm"]); cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
fig, axes = plt.subplots(1, 4, figsize=(21, 4.6))
for ax, M, t, fmt in [(axes[0], cm, "counts", "{:.0f}"), (axes[1], cmn, "row-normalised (= recall on the diagonal)", "{:.2f}")]:
    ax.imshow(M, cmap="Blues")
    for (i, j), v in np.ndenumerate(M): ax.text(j, i, fmt.format(v), ha="center", va="center", color="white" if v > M.max() * 0.6 else "black", fontsize=9)
    ax.set_xticks(range(5)); ax.set_yticks(range(5)); ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{WINNER}, seed {SEEDS[0]}: {t}")
w = 0.8 / len(SEEDS)
for j, s in enumerate(SEEDS): axes[2].bar(np.arange(5) + j * w, per_seed[s]["tuned"]["recall"], w, label=f"seed {s}")
axes[2].set_xticks(np.arange(5) + w * (len(SEEDS) - 1) / 2); axes[2].set_xticklabels(range(5)); axes[2].set_title("per-class recall"); axes[2].set_xlabel("grade"); axes[2].legend()
for s in SEEDS:
    if "ref_auc" in per_seed[s]["tuned"]:
        fpr, tpr, _ = roc_curve(per_seed[s]["y"] >= 2, per_seed[s]["score"]); axes[3].plot(fpr, tpr, label=f"seed {s} (AUC {per_seed[s]['tuned']['ref_auc']:.3f})")
axes[3].plot([0, 1], [0, 1], "k:"); axes[3].set_title("referable DR (grade >= 2)"); axes[3].set_xlabel("1 - specificity"); axes[3].set_ylabel("sensitivity"); axes[3].legend()
plt.tight_layout(); plt.savefig(RES_DIR / "B1_test_figures.png", dpi=130); plt.show()
fig, ax = plt.subplots(figsize=(6, 3.4))
for s in SEEDS:
    hh = pd.DataFrame(json.load(open(run_dir(WINNER, s) / "history.json"))); ax.plot(hh.epoch, hh.val_qwk_tuned, marker="o", label=f"seed {s}")
ax.set_xlabel("epoch"); ax.set_ylabel("validation QWK (tuned)"); ax.legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 10. Grad-CAM — what is the grading head looking at?
# Correct and failed test cases for several grades (seed `SEEDS[0]`). For B1 there is no lesion output, so this is the only "explanation" available.

# %%
def gradcam(model, head, x):
    model.eval(); model.zero_grad(set_to_none=True)
    feats = model.backbone.forward_features(x); feats.retain_grad()
    out = model.head_forward(feats)
    tgt = out[0, out.argmax()] if head == "ce" else out[0, 0] if head == "reg" else out.sum()
    tgt.backward()
    cam = F.relu((feats.grad.mean((2, 3), keepdim=True) * feats).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
    return cam / (cam.max() + 1e-8)

model_g, th_g = load_run_model(WINNER, SEEDS[0]); model_g.float()
try: model_g.backbone.set_grad_checkpointing(False)
except Exception: pass
yt = per_seed[SEEDS[0]]["y"]; pt = per_seed[SEEDS[0]]["pred_tuned"]
picks = []
for g_ in [0, 2, 4]:
    for ok_ in [True, False]:
        idx = np.where((yt == g_) & ((pt == g_) == ok_))[0]
        if len(idx): picks.append((int(idx[0]), ok_))
if picks:
    fig, axes = plt.subplots(2, len(picks), figsize=(3.6 * len(picks), 7.4), squeeze=False)
    for j, (i, ok_) in enumerate(picks):
        x_u8, _ = GradingDS(SETS["test"].iloc[[i]].reset_index(drop=True))[0]
        x = prep(x_u8[None].to(DEVICE), False).float().requires_grad_(True)
        cam = gradcam(model_g, WINNER, x)
        axes[0, j].imshow(x_u8.numpy()); axes[0, j].set_title(f"true {yt[i]} | pred {pt[i]} ({'correct' if ok_ else 'FAILED'})", fontsize=9)
        axes[1, j].imshow(x_u8.numpy()); axes[1, j].imshow(cam, cmap="jet", alpha=0.45)
    for a in axes.flat: a.axis("off")
    plt.tight_layout(); plt.savefig(RES_DIR / "B1_gradcam.png", dpi=130); plt.show()
del model_g; torch.cuda.empty_cache()

# %% [markdown]
# ## 11. "Final" row — TTA + 3-seed ensemble (reported **separately**)
# The TTA recipe is chosen on **validation** (no TTA / horizontal flip / 4 flips incl. vertical), never on test. Ensembling never enters the controlled comparison.

# %%
tta_val = {}
for name in TTA_CANDIDATES:
    rv = np.mean([get_preds(WINNER, s, "val", name)[0] for s in SEEDS], 0)
    sv, _ = decode(rv, WINNER); th_ = tune_thresholds(sv, SETS["val"].grade.values)
    tta_val[name] = (qwk(SETS["val"].grade.values, apply_thresholds(sv, th_)), th_)
print("validation QWK (tuned) per TTA recipe:", {k: round(v[0], 4) for k, v in tta_val.items()})
TTA_BEST = max(tta_val, key=lambda k: tta_val[k][0]); th_ens = tta_val[TTA_BEST][1]
reps_t = np.mean([get_preds(WINNER, s, "test", TTA_BEST)[0] for s in SEEDS], 0)
fin = eval_run(WINNER, None, "test", rep_override=reps_t, th=th_ens)
lo, hi = bootstrap_ci(fin["y"], fin["pred_tuned"])
print(f"FINAL ({TTA_BEST} TTA chosen on validation + {len(SEEDS)}-seed ensemble, {WINNER}): test QWK {fin['tuned']['qwk']:.4f} (95% CI {lo:.4f}-{hi:.4f}) | "
      f"macro-F1 {fin['tuned']['macro_f1']:.4f} | referable sens {fin['tuned']['ref_sens']:.3f} spec {fin['tuned']['ref_spec']:.3f} AUC {fin['tuned'].get('ref_auc', float('nan')):.3f}")
display(pd.DataFrame(np.array(fin["tuned"]["cm"]), index=[f"true {i}" for i in range(5)], columns=[f"pred {i}" for i in range(5)]))
json.dump(dict(winner=WINNER, tta=TTA_BEST, tta_val=tta_val, thresholds=th_ens, qwk=fin["tuned"]["qwk"], qwk_ci=[lo, hi], metrics=fin["tuned"]),
          open(RES_DIR / "final_tta_ensemble.json", "w"), indent=1, default=float)

# %% [markdown]
# ## 12. Compare two experiments on the same test images (paired bootstrap)
# Set `COMPARE_WITH` to another experiment folder (e.g. the DDR-only run when this one is DDR+FGADR, or `sampler` vs `weights`). Both must have the same loss and identical test keys (checked).

# %%
COMPARE_WITH = ""      # e.g. str(OUT_DIR / "experiments" / "<other experiment id>")
if COMPARE_WITH:
    other = Path(COMPARE_WITH); rows = []
    for s in SEEDS:
        fa, fb_ = run_dir(WINNER, s) / "preds_test_none.npz", other / "runs" / f"{WINNER}_s{s}" / "preds_test_none.npz"
        if not fb_.exists(): print("missing", fb_); continue
        za, zb = np.load(fa, allow_pickle=True), np.load(fb_, allow_pickle=True)
        assert list(za["keys"]) == list(zb["keys"]), "the two experiments do not use identical test images - comparison refused"
        tha = json.load(open(run_dir(WINNER, s) / "result.json"))["thresholds"]; thb = json.load(open(other / "runs" / f"{WINNER}_s{s}" / "result.json"))["thresholds"]
        pa = apply_thresholds(decode(za["rep"], WINNER)[0], tha); pb = apply_thresholds(decode(zb["rep"], WINNER)[0], thb)
        rows.append(dict(seed=s, **paired_bootstrap(za["y"], pa, pb)))
    if rows:
        display(pd.DataFrame(rows)); print(f"diff = QWK(this: {EXP_ID}) - QWK(other: {other.name}); p_not_better = share of resamples where this one is not better")

# %% [markdown]
# ## 13. What to carry forward
# * `master_splits_<hash>.csv` and `cohort_<name>_<hash>.csv` — the exact images; B2 and M1–M4 must use the same files.
# * `experiments/<id>/results/winner.json` — the frozen grading loss (`FORCE_LOSS` for later runs).
# * `experiments/<id>/runs/<loss>_s<seed>/preds_test_none.npz` — test predictions for paired bootstrap against B2 / M1–M3.
# * Report: Stage A table (validation), 3-seed test table (mean ± std, tuned cut-points), per-class recall, referable-DR sensitivity / specificity / AUC, confusion matrix, Grad-CAM, the QA tables/figures of section 5, and the "Final" row on its own line.
# * Self-test report: `TEST_REPORT` (section 2.9).

# %% [markdown]
# ## 14. Decision rule for macro F1 (after training, no retraining)
# The tuned cut-points above are chosen for **QWK**; they push predictions to the middle grades and lower macro F1.
# Here the model's saved probabilities are re-used: each grade's probability is multiplied by a weight
# (`P_c × e^{w_c}`, then argmax). The 4 weights (grade 0 fixed at 1) are tuned on **validation only** for macro F1;
# the test set is scored once. Nothing is trained, and the cell needs nothing else from this notebook
# (it reads `preds_*.npz` of the 3 seeds, the chosen TTA recipe, and the QWK cut-points from `final_tta_ensemble.json`).
# Report both rules; use the same rule (re-tuned on each model's own validation predictions) for M1–M4.

# %%
import numpy as np, pandas as pd, glob, json
from pathlib import Path
from sklearn.metrics import f1_score, cohen_kappa_score, recall_score, confusion_matrix
EXP_F1 = Path(globals().get("EXP_DIR") or glob.glob("DR_B1_out/experiments/DDR+FGADR_weights0.5_1024px*/")[0])
fin_ = json.load(open(EXP_F1 / "results" / "final_tta_ensemble.json"))
TTA_F1, TH_QWK = fin_["tta"], np.asarray(fin_["thresholds"])
def ens_preds(split, seeds=(42, 43, 44)):                       # 3-seed ensemble of the saved probabilities
    zs = [np.load(EXP_F1 / "runs" / f"ce_s{s}" / f"preds_{split}_{TTA_F1}.npz", allow_pickle=True) for s in seeds]
    assert all((z["keys"] == zs[0]["keys"]).all() and (z["y"] == zs[0]["y"]).all() for z in zs), "seeds disagree on images"
    return np.mean([z["rep"] for z in zs], 0).astype(np.float64), zs[0]["y"].astype(int)
Pv, yv = ens_preds("val"); Pt, yt = ens_preds("test")
mf1 = lambda y, p: f1_score(y, p, labels=range(5), average="macro", zero_division=0)
weighted = lambda P, w: (np.log(P + 1e-9) + w).argmax(1)      # = argmax of P_c * exp(w_c)
w_f1 = np.zeros(5)                                              # tuned on VALIDATION only (coordinate search)
for _ in range(4):
    for c in range(1, 5):
        grid = np.linspace(-2.5, 2.5, 101)
        w_f1[c] = grid[np.argmax([mf1(yv, weighted(Pv, np.r_[w_f1[:c], v, w_f1[c + 1:]])) for v in grid])]
rules = {"QWK cut-points (reported FINAL)": lambda P: np.searchsorted(np.sort(TH_QWK), P @ np.arange(5), side="right"),
         "argmax": lambda P: P.argmax(1),
         "class weights for macro F1": lambda P: weighted(P, w_f1)}
rows = []
for name, f in rules.items():
    pv, pt = f(Pv), f(Pt)
    rows.append({"rule": name, "val macro F1": mf1(yv, pv), "test macro F1": mf1(yt, pt),
                 "test QWK": cohen_kappa_score(yt, pt, weights="quadratic"), "test acc": (yt == pt).mean(),
                 **{f"F1 g{g}": v for g, v in enumerate(f1_score(yt, pt, labels=range(5), average=None, zero_division=0))},
                 **{f"recall g{g}": v for g, v in enumerate(recall_score(yt, pt, labels=range(5), average=None, zero_division=0))}})
tbl = pd.DataFrame(rows).set_index("rule").round(3)
print(f"TTA {TTA_F1}, 3-seed ensemble | weights chosen on validation: multiply by {np.round(np.exp(w_f1), 2)} (log {np.round(w_f1, 2)})")
display(tbl)
display(pd.DataFrame(confusion_matrix(yt, weighted(Pt, w_f1), labels=range(5)),
                     index=[f"true {i}" for i in range(5)], columns=[f"pred {i}" for i in range(5)]))
json.dump(dict(rule="class weights on probabilities, tuned on validation for macro F1", tta=TTA_F1,
               log_weights=w_f1.tolist(), multipliers=np.exp(w_f1).tolist(), table=tbl.reset_index().to_dict("records")),
          open(EXP_F1 / "results" / "macroF1_class_weights.json", "w"), indent=1, default=float)
print("saved", EXP_F1 / "results" / "macroF1_class_weights.json")
