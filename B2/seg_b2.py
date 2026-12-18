"""B2 segmentation baseline (Phase II §2.3): encoder + U-Net decoder, 4 sigmoid lesion maps (MA, HE, EX, SE).

Reads the frozen preprocessing cache from 01_preprocessing.ipynb (s<size>/<key>.jpg, <key>_mask.png, meta.csv)
and never writes to it. The same module trains:
  * B2  - DDR lesion masks + DDR grade-0 negatives (the controlled baseline), and
  * B2F - the same plus FGADR lesion masks as an extra annotated source (extra_meta / extra_mix).

Sprint-plan rules built in:
  * budget counted in segmentation crops seen (seg_crops_total x budget_frac), not wall-clock time
  * seeds change only random parts: decoder init, crop positions, augmentation, data order
    (every training sample i is generated from rng(seed, i), so resume and determinism are exact)
  * loss masked by FOV and by per-image valid_* flags; an invalid channel gives exactly zero loss and gradient
  * checkpoint selection on val mean AP only; test predictions are exported, never scored here
  * resumable last.pt every ckpt_every_steps; export contract of §5 (8-bit maps, plain and flip-TTA separate)
CLI:  python seg_b2.py '{"seed": 1}'      (JSON overrides; B2_OVERRIDES env var is merged on top)
"""
import os, sys, json, math, time, hashlib, subprocess, platform
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.checkpoint import checkpoint

import ddr_preprocess as P

cv2.setNumThreads(1)
LESIONS = list(P.LESIONS)                      # ['MA', 'HE', 'EX', 'SE'] = bits 0-3 of the packed mask
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
CONFIG_VERSION = 'b2-v1'

DEFAULTS = dict(
    variant='B2',                 # 'B2' (DDR only) or 'B2F' (DDR + FGADR)
    tag='',                       # e.g. 'lock-bce_dice' for loss-lock runs
    seed=0,
    cache_dir='/data/iyassine/cw-26-dl-7/ddr_cache',   # parent of s1024/ (same as preprocessing CFG['cache_dir'])
    img_size=1024,                # working scale chosen at G1 (1024, or 768 fallback for ALL variants)
    crop=512,
    runs_dir='/data/iyassine/cw-26-dl-7/runs',
    repo_dir='.',                 # git repo whose commit is recorded
    run_by='',                    # which account / machine ran it (recorded only)
    commit='',                    # set by hand where there is no git checkout (e.g. Colab): the team repo commit
    extra_meta=[],                # B2F: [path to fgadr_meta.csv]
    extra_mix=0.0,                # B2F: share of annotated crops drawn from the extra source
    # model
    encoder='efficientnet-b3',    # primary; 'resnet34' is the fallback
    encoder_weights='imagenet',
    grad_ckpt=True,
    # data
    color_mode='clahe',           # 'clahe' (default) | 'ben' | 'none'  - applied to images, never to masks
    lesion_crop_p=0.5,            # half of the annotated crops are centred on a lesion pixel
    lesion_class_p=dict(MA=0.35, HE=0.15, EX=0.15, SE=0.35),   # MA and SE oversampled
    neg_frac=0.25,                # share of crops that are grade-0 negatives (all-zero targets)
    neg_weight=0.1,               # low loss weight for grade-0 negatives (noisy labels)
    aug=dict(brightness=0.10, contrast=0.15, gamma=0.15, saturation=0.10, hue=0.02, rotate=15.0, scale=0.10),
    # loss
    seg_loss='bce_dice',          # 'bce_dice' | 'focal_tversky'  (G2 lock candidates; BCE term identical in both)
    pos_weight_cap=30.0,          # BCE pos_weight = min(cap, sqrt(neg/pos)) per lesion, from training masks
    smooth=1.0,
    tversky_alpha=0.7, tversky_beta=0.3, tversky_gamma=0.75,  # alpha weights FN (recall), Abraham & Khan 2019
    # schedule (budget = crops seen; set at G1)
    seg_crops_total=48000,
    budget_frac=1.0,              # 0.4 for the loss-lock runs
    batch_size=8, accum=1,
    lr=3e-4, enc_lr_mult=1.0, weight_decay=1e-4, warmup_frac=0.05, grad_clip=1.0,
    amp=True,
    # bookkeeping
    num_workers=8,
    val_every_crops=4000,
    ckpt_every_steps=200,
    log_every_steps=1,
    eval_batch=2,
    tta_flips=['h', 'v'],
)
NON_CONTROL_KEYS = {'extra_meta', 'run_by', 'num_workers', 'eval_batch', 'runs_dir', 'repo_dir', 'cache_dir', 'log_every_steps', 'ckpt_every_steps'}


def make_cfg(overrides=None):
    cfg = json.loads(json.dumps(DEFAULTS))
    for k, v in (overrides or {}).items():
        if k not in cfg:
            raise KeyError(f'unknown config key: {k}')
        cfg[k] = v
    return cfg


# ======================================================================= data
def cache_path(cfg):
    return Path(cfg['cache_dir']) / f"s{cfg['img_size']}"


def _as_bool(s):
    return s.astype(str).str.strip().str.lower().isin(['true', '1'])


def load_meta(cfg):
    cache = cache_path(cfg)
    m = pd.read_csv(cache / 'meta.csv')
    m['img_dir'], m['source'] = str(cache), 'ddr'
    parts = [m]
    for p in cfg['extra_meta']:
        e = pd.read_csv(p)
        assert {'img_dir', 'source'} <= set(e.columns), f'{p} needs img_dir and source columns'
        parts.append(e)
    m = pd.concat(parts, ignore_index=True)
    for c in ['use_grading', 'use_seg'] + [f'valid_{l}' for l in LESIONS]:
        m[c] = _as_bool(m[c])
    return m


def make_pools(meta):
    """Annotated training images, grade-0 negatives, and DDR val/test segmentation images."""
    seg = meta.kind.eq('seg')
    ann = meta[seg & meta.use_seg & meta.split.eq('train')]
    seg_groups = set(meta[seg].group)                       # every annotated photo (any split, any source)
    neg = meta[meta.kind.eq('grade') & meta.use_grading & meta.split.eq('train') & meta.grade.eq(0)
               & ~meta.group.isin(seg_groups)]
    ddr_seg = meta[seg & meta.use_seg & meta.source.eq('ddr')]
    return dict(ann_ddr=ann[ann.source.eq('ddr')].reset_index(drop=True),
                ann_extra=ann[~ann.source.eq('ddr')].reset_index(drop=True),
                neg=neg.reset_index(drop=True),
                val=ddr_seg[ddr_seg.split.eq('val')].reset_index(drop=True),
                test=ddr_seg[ddr_seg.split.eq('test')].reset_index(drop=True))


def read_cached(row):
    img = cv2.imread(f"{row['img_dir']}/{row['key']}.jpg", cv2.IMREAD_COLOR)
    packed = cv2.imread(f"{row['img_dir']}/{row['key']}_mask.png", cv2.IMREAD_UNCHANGED)
    if img is None or packed is None:
        raise FileNotFoundError(f"{row['img_dir']}/{row['key']}")
    les, fov = P.unpack_masks(packed)
    return np.ascontiguousarray(img[..., ::-1]), les.astype(np.uint8), fov


def valid_of(row, is_neg):
    return np.ones(len(LESIONS), bool) if is_neg else np.array([bool(row[f'valid_{l}']) for l in LESIONS])


def photometric(img, fov, rng, a):
    """Brightness / contrast / gamma / saturation / hue jitter inside the FOV (before the colour transform)."""
    x = img.astype(np.float32)
    f = fov.astype(bool)
    mu = x[f].mean(0) if f.any() else x.reshape(-1, 3).mean(0)
    x = (x - mu) * rng.uniform(1 - a['contrast'], 1 + a['contrast']) + mu + rng.uniform(-a['brightness'], a['brightness']) * 255
    x = 255.0 * np.power(np.clip(x, 0, 255) / 255.0, math.exp(rng.uniform(-a['gamma'], a['gamma'])))
    if a['saturation'] > 0 or a['hue'] > 0:
        hsv = cv2.cvtColor(np.clip(x, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-a['hue'], a['hue']) * 180) % 180
        hsv[..., 1] *= rng.uniform(1 - a['saturation'], 1 + a['saturation'])
        x = cv2.cvtColor(np.clip(hsv, 0, [179, 255, 255]).astype(np.uint8), cv2.COLOR_HSV2RGB)
    return np.clip(x, 0, 255).astype(np.uint8) * fov[..., None]


def pick_centre(les, valid, fov, rng, cfg, lesion_crop):
    """Centre of the crop: a random pixel of a (weighted) lesion class, or a random FOV pixel."""
    H, W = fov.shape
    if lesion_crop:
        present = [c for c in range(len(LESIONS)) if valid[c] and les[c].any()]
        if present:
            w = np.array([cfg['lesion_class_p'][LESIONS[c]] for c in present], np.float64)
            c = present[rng.choice(len(present), p=w / w.sum())]
            ys, xs = np.nonzero(les[c])
            k = rng.integers(len(ys))
            j = cfg['crop'] // 4
            return int(ys[k] + rng.integers(-j, j + 1)), int(xs[k] + rng.integers(-j, j + 1)), LESIONS[c]
    for _ in range(100):
        y, x = int(rng.integers(H)), int(rng.integers(W))
        if fov[y, x]:
            return y, x, ''
    return H // 2, W // 2, ''


def crop_at(arrs, cy, cx, c, H, W):
    y0 = int(np.clip(cy - c // 2, 0, max(0, H - c)))
    x0 = int(np.clip(cx - c // 2, 0, max(0, W - c)))
    return [a[..., y0:y0 + c, x0:x0 + c] if a.ndim == 3 and a.shape[0] == len(LESIONS) else a[y0:y0 + c, x0:x0 + c]
            for a in arrs]


def geometric(img, les, fov, rng, a, c):
    """D4 (rot90 x flip) + small rotation/scale. Image bilinear, masks nearest; borders become outside-FOV."""
    k = int(rng.integers(4))
    img, les, fov = np.rot90(img, k), np.rot90(les, k, axes=(1, 2)), np.rot90(fov, k)
    if rng.random() < 0.5:
        img, les, fov = img[:, ::-1], les[:, :, ::-1], fov[:, ::-1]
    img, les, fov = (np.ascontiguousarray(v) for v in (img, les, fov))
    if a['rotate'] > 0 or a['scale'] > 0:
        M = cv2.getRotationMatrix2D((c / 2 - 0.5, c / 2 - 0.5), rng.uniform(-a['rotate'], a['rotate']),
                                    rng.uniform(1 - a['scale'], 1 + a['scale']))
        img = cv2.warpAffine(img, M, (c, c), flags=cv2.INTER_LINEAR, borderValue=0)
        les = np.stack([cv2.warpAffine(l, M, (c, c), flags=cv2.INTER_NEAREST, borderValue=0) for l in les])
        fov = cv2.warpAffine(fov, M, (c, c), flags=cv2.INTER_NEAREST, borderValue=0)
    return img, les, fov


def normalize(img, fov):
    """ImageNet normalisation; everything outside the FOV is set to the constant 0."""
    x = (img.astype(np.float32) - MEAN) / STD
    x[fov == 0] = 0.0
    return np.ascontiguousarray(x.transpose(2, 0, 1))


class SegTrainStream(Dataset):
    """Item j is global training sample start + j, generated only from rng(seed, start + j)."""

    def __init__(self, cfg, pools, start=0, length=0, augment=True):
        self.cfg, self.start, self.length, self.augment = cfg, int(start), int(length), augment
        self.ann_ddr = pools['ann_ddr'].to_dict('records')
        self.ann_extra = pools['ann_extra'].to_dict('records') if cfg['extra_mix'] > 0 else []
        self.neg = pools['neg'].to_dict('records')
        assert self.ann_ddr or self.ann_extra, 'no annotated training images'

    def __len__(self):
        return self.length

    def sample(self, i):
        cfg = self.cfg
        rng = np.random.default_rng([int(cfg['seed']), int(i)])
        is_neg = bool(self.neg) and rng.random() < cfg['neg_frac']
        if is_neg:
            row = self.neg[rng.integers(len(self.neg))]
        else:
            use_extra = bool(self.ann_extra) and (not self.ann_ddr or rng.random() < cfg['extra_mix'])
            pool = self.ann_extra if use_extra else self.ann_ddr
            row = pool[rng.integers(len(pool))]
        img, les, fov = read_cached(row)
        if is_neg:
            les[:] = 0                                           # No-DR image: all-zero lesion targets
        valid = valid_of(row, is_neg)
        if self.augment:
            img = photometric(img, fov, rng, cfg['aug'])
        img = P.color_transform(img, fov, cfg['color_mode'])
        lesion_crop = (not is_neg) and rng.random() < cfg['lesion_crop_p']
        cy, cx, cls = pick_centre(les, valid, fov, rng, cfg, lesion_crop)
        c = cfg['crop']
        img, les, fov = crop_at([img, les, fov], cy, cx, c, *fov.shape)
        if self.augment:
            img, les, fov = geometric(img, les, fov, rng, cfg['aug'], c)
        les = les * fov[None]                                    # no lesion pixels outside the FOV
        return dict(image=torch.from_numpy(normalize(img, fov)),
                    target=torch.from_numpy(les.astype(np.float32)),
                    valid=torch.from_numpy(valid),
                    fov=torch.from_numpy(fov[None].astype(np.float32)),
                    weight=torch.tensor(cfg['neg_weight'] if is_neg else 1.0, dtype=torch.float32),
                    is_neg=is_neg, key=row['key'], source=row['source'], centre_class=cls)

    def __getitem__(self, j):
        return self.sample(self.start + j)


class FullImages(Dataset):
    """Whole cached images (img_size x img_size) for validation / export: colour transform, no augmentation."""

    def __init__(self, cfg, rows):
        self.cfg, self.rows = cfg, rows.to_dict('records')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        img, les, fov = read_cached(row)
        img = P.color_transform(img, fov, self.cfg['color_mode'])
        return dict(image=torch.from_numpy(normalize(img, fov)), target=torch.from_numpy(les.astype(np.float32)),
                    valid=torch.from_numpy(valid_of(row, False)), fov=torch.from_numpy(fov[None].astype(np.float32)),
                    key=row['key'])


# ======================================================================= loss
def compute_pos_weight(pools, cfg):
    rows = pd.concat([pools['ann_ddr']] + ([pools['ann_extra']] if cfg['extra_mix'] > 0 else []))
    pw = []
    for l in LESIONS:
        r = rows[rows[f'valid_{l}']]
        pos, tot = float(r[f'px_{l}'].sum()), float(r['fov_px'].sum())
        pw.append(float(min(cfg['pos_weight_cap'], max(1.0, math.sqrt((tot - pos) / max(pos, 1.0))))))
    return pw


def seg_loss(logits, target, valid, fov, weight, pos_weight, cfg):
    """Masked, FOV-restricted loss.  m[b,c,h,w] = fov[b,h,w] * valid[b,c] * weight[b].
    BCE (positive-weighted) + region term: soft Dice ('bce_dice') or Focal Tversky ('focal_tversky').
    The region term is averaged over channels that have at least one valid positive pixel in the batch; on a channel
    with no lesion pixels a soft Dice/Tversky can never reach 0 and only pushes every probability down, so false
    positives there are left to the BCE term (this is how grade-0 negatives act). Invalid channels give exactly zero
    loss and gradient in both terms."""
    logits = logits.float()
    m = fov * valid[:, :, None, None].float() * weight[:, None, None, None]
    pw = torch.as_tensor(pos_weight, device=logits.device, dtype=torch.float32)[None, :, None, None]
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw, reduction='none')
    bce = (bce * m).sum() / m.sum().clamp_min(1.0)
    p = torch.sigmoid(logits)
    dims = (0, 2, 3)
    tp, fp, fn = (p * target * m).sum(dims), (p * (1 - target) * m).sum(dims), ((1 - p) * target * m).sum(dims)
    s = cfg['smooth']
    if cfg['seg_loss'] == 'bce_dice':
        region = 1 - (2 * tp + s) / (2 * tp + fp + fn + s)
    elif cfg['seg_loss'] == 'focal_tversky':
        ti = (tp + s) / (tp + cfg['tversky_alpha'] * fn + cfg['tversky_beta'] * fp + s)
        region = (1 - ti).clamp_min(1e-6) ** cfg['tversky_gamma']
    else:
        raise ValueError(cfg['seg_loss'])
    active = (m.sum(dims) > 0) & ((target * m).sum(dims) > 0)
    region_mean = region[active].mean() if active.any() else logits.sum() * 0
    return bce + region_mean, dict(bce=bce.detach(), region=region_mean.detach(),
                                   region_c=torch.where(active, region, torch.full_like(region, float('nan'))).detach())


# ======================================================================= model
def enable_encoder_checkpointing(model):
    """Recompute encoder activations in the backward pass (gradient checkpointing for the whole encoder)."""
    enc, orig = model.encoder, model.encoder.forward

    def fwd(x):
        if enc.training and torch.is_grad_enabled():
            return list(checkpoint(lambda t: tuple(orig(t)), x, use_reentrant=False))
        return orig(x)

    enc.forward = fwd
    return model


def build_model(cfg):
    import segmentation_models_pytorch as smp
    torch.manual_seed(int(cfg['seed']))           # seeds the decoder / head init; encoder = same pretrained weights
    model = smp.Unet(encoder_name=cfg['encoder'], encoder_weights=cfg['encoder_weights'] or None,
                     in_channels=3, classes=len(LESIONS), activation=None)
    if cfg['grad_ckpt']:
        enable_encoder_checkpointing(model)
    return model


def amp_setup(cfg, device):
    if not (cfg['amp'] and device.type == 'cuda'):
        return False, torch.float32
    # bfloat16 only on GPUs with native support (compute capability >= 8, e.g. A100/L4); T4/V100/P100 use float16
    # (torch.cuda.is_bf16_supported() is also True where bf16 is only emulated, which is very slow)
    return True, (torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16)


# ======================================================================= metrics (val only)
class APMeter:
    """Pixel-wise AP / best-Dice per lesion on 8-bit probability maps (same quantisation as the export).
    Pixels counted: inside the FOV, valid channels only, all images of the split pooled."""

    def __init__(self):
        self.pos = np.zeros((len(LESIONS), 256), np.int64)
        self.neg = np.zeros((len(LESIONS), 256), np.int64)

    def update(self, q, target, valid, fov):
        f = fov[:, 0] > 0
        for c in range(len(LESIONS)):
            m = f & valid[:, c].view(-1, 1, 1)
            qc, tc = q[:, c][m].long(), target[:, c][m] > 0.5
            self.pos[c] += torch.bincount(qc[tc], minlength=256).cpu().numpy()
            self.neg[c] += torch.bincount(qc[~tc], minlength=256).cpu().numpy()

    def _curves(self, c):
        tp, fp = self.pos[c][::-1].cumsum(), self.neg[c][::-1].cumsum()     # threshold t = 255 .. 0 (pred = q >= t)
        return tp, fp, self.pos[c].sum()

    def ap(self):
        out = {}
        for c, l in enumerate(LESIONS):
            tp, fp, P_ = self._curves(c)
            if P_ == 0:
                out[l] = float('nan'); continue
            prec, rec = tp / np.maximum(tp + fp, 1), tp / P_
            out[l] = float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))
        out['mean'] = float(np.nanmean([out[l] for l in LESIONS]))
        return out

    def best_dice(self):
        out = {}
        for c, l in enumerate(LESIONS):
            tp, fp, P_ = self._curves(c)
            if P_ == 0:
                out[l] = dict(threshold_q=None, threshold=None, dice=float('nan')); continue
            d = 2 * tp / np.maximum(tp + fp + P_, 1)
            k = int(np.argmax(d))
            out[l] = dict(threshold_q=int(255 - k), threshold=round((255 - k) / 255, 4), dice=float(d[k]))
        return out


@torch.no_grad()
def predict(model, x, flips, amp_on, dtype):
    def f(t):
        with torch.autocast('cuda', dtype=dtype, enabled=amp_on):
            return torch.sigmoid(model(t).float())
    p = f(x)
    for fl in flips:
        d = [3] if fl == 'h' else [2]
        p = p + f(x.flip(d)).flip(d)
    return p / (1 + len(flips))


@torch.no_grad()
def run_full(model, rows, cfg, device, tta=False, save_dir=None, score=True, desc=''):
    """Full-image inference. Optionally saves <key>.npz (uint8 [4,H,W], 0 outside FOV). Returns an APMeter or None."""
    model.eval()
    amp_on, dtype = amp_setup(cfg, device)
    meter = APMeter() if score else None
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
    dl = DataLoader(FullImages(cfg, rows), batch_size=cfg['eval_batch'], shuffle=False,
                    num_workers=min(cfg['num_workers'], 4), pin_memory=device.type == 'cuda')
    for b in dl:
        x = b['image'].to(device, non_blocking=True)
        fov = b['fov'].to(device)
        q = (predict(model, x, cfg['tta_flips'] if tta else [], amp_on, dtype) * 255).round().to(torch.uint8)
        q = q * (fov > 0).to(torch.uint8)
        if meter is not None:
            meter.update(q, b['target'].to(device), b['valid'].to(device), fov)
        if save_dir:
            qn = q.cpu().numpy()
            for i, k in enumerate(b['key']):
                np.savez_compressed(Path(save_dir) / f'{k}.npz', prob=qn[i])
    return meter


# ======================================================================= run bookkeeping
def git_commit(repo_dir):
    try:
        h = subprocess.run(['git', '-C', str(repo_dir), 'rev-parse', '--short=8', 'HEAD'],
                           capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(['git', '-C', str(repo_dir), 'status', '--porcelain'],
                                    capture_output=True, text=True).stdout.strip())
        return h, dirty
    except Exception:
        return 'nogit', None


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def resolve_commit(cfg):
    if cfg.get('commit'):
        return str(cfg['commit'])[:8], None
    return git_commit(cfg['repo_dir'])


def run_name(cfg, commit):
    return f"{cfg['variant']}{'-' + cfg['tag'] if cfg['tag'] else ''}_s{cfg['seed']}_{commit}"


def budget(cfg):
    crops_per_step = cfg['batch_size'] * cfg['accum']
    total_crops = int(round(cfg['seg_crops_total'] * cfg['budget_frac']))
    return crops_per_step, total_crops // crops_per_step


def _append_csv(path, row):
    df = pd.DataFrame([row])
    df.to_csv(path, mode='a', header=not Path(path).exists(), index=False)


def make_optimizer(model, cfg, total_steps):
    enc = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc}
    rest = [p for p in model.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW([{'params': enc, 'lr': cfg['lr'] * cfg['enc_lr_mult']}, {'params': rest, 'lr': cfg['lr']}],
                            weight_decay=cfg['weight_decay'])
    warm = max(1, int(cfg['warmup_frac'] * total_steps))

    def lam(s):
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total_steps - warm))))
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lam)


def train(cfg, run_dir=None, max_steps=None, verbose=True):
    """Train (or resume) one run. Stops after max_steps optimizer steps if given (used by the resume test)."""
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    meta = load_meta(cfg)
    pools = make_pools(meta)
    if len(pools['val']) == 0:
        raise RuntimeError('no DDR segmentation val images in meta.csv - model selection needs them; check the preprocessing / download')
    commit, dirty = resolve_commit(cfg)
    run_dir = Path(run_dir) if run_dir else Path(cfg['runs_dir']) / run_name(cfg, commit)
    run_dir.mkdir(parents=True, exist_ok=True)

    info = dict(config=cfg, config_version=CONFIG_VERSION, commit=commit, git_dirty=dirty,
                meta_sha256=sha256(cache_path(cfg) / 'meta.csv'),
                extra_meta_sha256={p: sha256(p) for p in cfg['extra_meta']},
                seed=cfg['seed'], resolution=cfg['img_size'], crop=cfg['crop'],
                counts={k: int(len(v)) for k, v in pools.items()},
                pos_weight=dict(zip(LESIONS, compute_pos_weight(pools, cfg))),
                torch=torch.__version__, python=platform.python_version(),
                gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu')
    cfg_file = run_dir / 'config.json'
    if cfg_file.exists():                      # resuming: the controlled settings must not have changed
        old = json.loads(cfg_file.read_text())['config']
        diff = {k for k in cfg if k not in NON_CONTROL_KEYS and old.get(k) != cfg[k]}
        if diff:
            raise RuntimeError(f'{run_dir} was started with different settings for {sorted(diff)}; '
                               'use a new run folder (control rule)')
    else:
        cfg_file.write_text(json.dumps(info, indent=2))

    pos_weight = compute_pos_weight(pools, cfg)
    model = build_model(cfg).to(device)
    crops_per_step, total_steps = budget(cfg)
    opt, sched = make_optimizer(model, cfg, total_steps)
    amp_on, dtype = amp_setup(cfg, device)
    scaler = torch.amp.GradScaler('cuda', enabled=amp_on and dtype == torch.float16)
    step, best = 0, dict(mean=-1.0, step=-1)
    last = run_dir / 'last.pt'
    if last.exists():
        st = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(st['model']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
        scaler.load_state_dict(st['scaler']); step, best = st['step'], st['best']
        if verbose:
            print(f'resumed from step {step}/{total_steps}')
    if verbose:
        print(f"run: {run_dir.name} | {total_steps} steps x {crops_per_step} crops = {total_steps * crops_per_step} crops | "
              f"device {device} amp={amp_on}({dtype}) | train imgs ddr={len(pools['ann_ddr'])} "
              f"extra={len(pools['ann_extra']) if cfg['extra_mix'] > 0 else 0} neg={len(pools['neg'])} val={len(pools['val'])}")

    end = total_steps if max_steps is None else min(total_steps, max_steps)
    if step >= end:
        return run_dir
    ds = SegTrainStream(cfg, pools, start=step * crops_per_step, length=(end - step) * crops_per_step)
    dl = DataLoader(ds, batch_size=cfg['batch_size'], shuffle=False, drop_last=True,
                    num_workers=cfg['num_workers'], pin_memory=device.type == 'cuda',
                    persistent_workers=cfg['num_workers'] > 0, prefetch_factor=4 if cfg['num_workers'] > 0 else None)
    val_every = max(1, cfg['val_every_crops'] // crops_per_step)
    it, t0 = iter(dl), time.time()
    model.train()

    def save_last():
        tmp = run_dir / 'last.pt.tmp'
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), step=step, best=best), tmp)
        os.replace(tmp, last)

    while step < end:
        opt.zero_grad(set_to_none=True)
        acc = dict(loss=0.0, bce=0.0, region=0.0, rc=np.zeros(len(LESIONS)), n_neg=0)
        for _ in range(cfg['accum']):
            b = next(it)
            x = b['image'].to(device, non_blocking=True)
            with torch.autocast('cuda', dtype=dtype, enabled=amp_on):
                logits = model(x)
            loss, parts = seg_loss(logits, b['target'].to(device), b['valid'].to(device), b['fov'].to(device),
                                   b['weight'].to(device), pos_weight, cfg)
            if not torch.isfinite(loss):
                save_last()
                raise FloatingPointError(f'non-finite loss at step {step}')
            scaler.scale(loss / cfg['accum']).backward()
            acc['loss'] += loss.item() / cfg['accum']; acc['bce'] += parts['bce'].item() / cfg['accum']
            acc['region'] += parts['region'].item() / cfg['accum']
            acc['rc'] += np.nan_to_num(parts['region_c'].cpu().numpy()) / cfg['accum']
            acc['n_neg'] += int(b['is_neg'].sum())
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
        scaler.step(opt); scaler.update(); sched.step()
        step += 1
        if step % cfg['log_every_steps'] == 0 or step == end:
            _append_csv(run_dir / 'train_log.csv', dict(
                step=step, crops_seen=step * crops_per_step, loss=acc['loss'], bce=acc['bce'], region=acc['region'],
                **{f'region_{l}': acc['rc'][i] for i, l in enumerate(LESIONS)}, n_neg=acc['n_neg'],
                grad_norm=float(gn), lr=sched.get_last_lr()[-1], sec=time.time() - t0))
        if step % val_every == 0 or step == total_steps:
            ap = run_full(model, pools['val'], cfg, device).ap()
            is_best = ap['mean'] > best['mean']
            if is_best:
                best = dict(mean=ap['mean'], step=step, **{l: ap[l] for l in LESIONS})
                torch.save(dict(model=model.state_dict(), step=step, val_ap=ap), run_dir / 'best.pt')
            _append_csv(run_dir / 'val_log.csv', dict(step=step, crops_seen=step * crops_per_step,
                                                      **{f'AP_{l}': ap[l] for l in LESIONS}, AP_mean=ap['mean'],
                                                      best=is_best))
            if verbose:
                print(f"  step {step}/{total_steps}  loss {acc['loss']:.4f}  val AP " +
                      ' '.join(f"{l}={ap[l]:.3f}" for l in LESIONS) + f"  mean={ap['mean']:.4f}{'  *best' if is_best else ''}"
                      f"  ({(time.time() - t0) / 60:.1f} min)")
            model.train()
            save_last()
        elif step % cfg['ckpt_every_steps'] == 0 or step == end:
            save_last()
    if step == total_steps:
        (run_dir / 'TRAINING_DONE').write_text(json.dumps(dict(step=step, best=best), indent=2))
    return run_dir


# ======================================================================= export (§5 contract)
def export(run_dir, cfg, splits=('val', 'test'), verbose=True):
    """Best-on-val checkpoint -> 8-bit probability maps for val and test, plain and flip-TTA in separate folders.
    Scores nothing on test. Picks per-lesion mask thresholds on val (plain maps) for the evaluator."""
    run_dir = Path(run_dir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pools = make_pools(load_meta(cfg))
    model = build_model(dict(cfg, encoder_weights=None)).to(device)
    st = torch.load(run_dir / 'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(st['model'])
    index = []
    val_meter = None
    for split in splits:
        for tta in (False, True):
            d = run_dir / f"pred_{split}{'_tta' if tta else ''}"
            m = run_full(model, pools[split], cfg, device, tta=tta, save_dir=d, score=(split == 'val' and not tta))
            if m is not None:
                val_meter = m
            index += [dict(key=k, split=split, tta=tta, file=f'{d.name}/{k}.npz') for k in pools[split].key]
            if verbose:
                print(f'  exported {split} tta={tta}: {len(pools[split])} maps -> {d.name}/')
    pd.DataFrame(index).to_csv(run_dir / 'pred_index.csv', index=False)
    thr = val_meter.best_dice() if val_meter else {}
    val_ap = val_meter.ap() if val_meter else {}
    (run_dir / 'thresholds_val.json').write_text(json.dumps(dict(
        chosen_on='val (plain, no TTA)', rule='threshold maximising pixel Dice per lesion; pred = q >= threshold_q',
        thresholds=thr, val_AP_plain=val_ap), indent=2))
    (run_dir / 'export_manifest.json').write_text(json.dumps(dict(
        variant=cfg['variant'], seed=cfg['seed'], best_step=st['step'], best_val_ap=st['val_ap'],
        lesions=LESIONS, map_format='npz, key "prob": uint8 [4, H, W] = round(sigmoid * 255); 0 outside the FOV; '
                                     'channel order = lesions',
        resolution=cfg['img_size'], tta_flips=cfg['tta_flips'],
        ap_definition='pixel-wise AP per lesion over all images of the split pooled, inside FOV, valid channels '
                      'only, on the 8-bit maps (thresholds 255..0); ground truth = bits 0-3 of <key>_mask.png in the cache',
        note='TTA maps are for the Final row only, never for the controlled comparison. Test maps are not scored here.'),
        indent=2))
    return run_dir


def check_export(run_dir, cfg):
    """Checklist for §5: returns a dict of item -> ok."""
    run_dir = Path(run_dir)
    pools = make_pools(load_meta(cfg))
    ok = {f: (run_dir / f).exists() for f in ['config.json', 'train_log.csv', 'val_log.csv', 'best.pt', 'last.pt',
                                              'TRAINING_DONE', 'pred_index.csv', 'export_manifest.json', 'thresholds_val.json']}
    for split in ('val', 'test'):
        for suf in ('', '_tta'):
            d = run_dir / f'pred_{split}{suf}'
            ok[f'pred_{split}{suf} ({len(pools[split])} maps)'] = d.is_dir() and \
                set(p.stem for p in d.glob('*.npz')) == set(pools[split].key)
    return ok


def lock_decision(runs_dir, variant='B2', seed=0, margin=0.01):
    """Gate G2 rule: best mean val AP; if within `margin`, prefer the better (AP_MA + AP_SE) / 2."""
    rows = []
    for d in sorted(Path(runs_dir).glob(f'{variant}-lock-*_s{seed}_*')):
        v = d / 'val_log.csv'
        if not v.exists() or not (d / 'TRAINING_DONE').exists():     # only finished lock runs count
            continue
        best = pd.read_csv(v).sort_values('AP_mean').iloc[-1]
        rows.append(dict(run=d.name, loss=d.name.split('-lock-')[1].split('_s')[0], step=int(best.step),
                         **{c: best[c] for c in best.index if c.startswith('AP_')}))
    if not rows:
        return None, pd.DataFrame()
    df = pd.DataFrame(rows).sort_values('AP_mean', ascending=False).reset_index(drop=True)
    df['AP_MA_SE'] = df[['AP_MA', 'AP_SE']].mean(axis=1, skipna=True)
    top = df.iloc[0]
    close = df[df.AP_mean >= top.AP_mean - margin]
    winner = close.sort_values('AP_MA_SE', ascending=False).iloc[0] if len(close) > 1 else top
    return winner['loss'], df


def decide(runs_dir, write=True):
    """G2 decision from the two finished B2 lock runs; writes runs_dir/G2_seg_loss_decision.json. Returns the loss or None."""
    f = Path(runs_dir) / 'G2_seg_loss_decision.json'
    if f.exists():
        return json.loads(f.read_text())['seg_loss']
    winner, tbl = lock_decision(runs_dir, variant='B2', seed=0)
    if winner is None or len(tbl) < 2:
        print(f'G2 not decided: {len(tbl)}/2 B2 lock runs finished')
        return None
    if write:
        f.write_text(json.dumps(dict(seg_loss=winner, rule='best val mean AP; within 0.01 -> better (AP_MA+AP_SE)/2',
                                     table=tbl.to_dict('records'), decided_by='seg_b2.py decide',
                                     decided=time.strftime('%Y-%m-%d %H:%M')), indent=2, default=float))
    print(tbl.round(4).to_string(index=False))
    print('G2 seg loss =', winner)
    return winner


if __name__ == '__main__':
    # python seg_b2.py '{"seed": 1, ...}'           train (resumes from last.pt) + export
    # python seg_b2.py decide '{"runs_dir": ...}'   write the G2 decision from the two finished B2 lock runs
    # "seg_loss": "auto" reads the G2 decision (and makes it, if both lock runs are finished)
    args = sys.argv[1:]
    if args and args[0] == 'decide':
        ov = json.loads(args[1]) if len(args) > 1 else {}
        sys.exit(0 if decide(make_cfg(ov)['runs_dir']) else 1)
    ov = json.loads(args[0]) if args else {}
    ov.update(json.loads(os.environ.get('B2_OVERRIDES', '{}')))
    if ov.get('seg_loss') == 'auto':
        loss = decide(make_cfg({k: v for k, v in ov.items() if k != 'seg_loss'})['runs_dir'])
        if loss is None:
            sys.exit('seg_loss=auto but the G2 decision is not available yet (both B2 lock runs must be finished)')
        ov['seg_loss'] = loss
    cfg = make_cfg(ov)
    print('config:', json.dumps({k: cfg[k] for k in ['variant', 'seed', 'seg_loss', 'budget_frac', 'tag', 'img_size',
                                                     'encoder', 'seg_crops_total', 'extra_mix']}))
    rd = train(cfg)
    if (rd / 'TRAINING_DONE').exists():
        if not (rd / 'export_manifest.json').exists():
            export(rd, cfg)
        print(json.dumps(check_export(rd, cfg), indent=2))
