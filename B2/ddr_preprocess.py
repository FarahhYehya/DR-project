"""Preprocessing for DDR fundus images: FOV crop, FOV masking, one working scale, mask resizing, colour transforms."""
import numpy as np
import cv2

LESIONS = ['MA', 'HE', 'EX', 'SE']
FOV_BIT = 7          # bit of the packed mask PNG that stores the FOV


# ---------------------------------------------------------------- geometry
def find_fov(img_bgr, erode_frac=0.005):
    """Locate the circular retina. Returns the bounding box (y0, y1, x0, x1) and a full-resolution FOV mask (uint8 0/1).
    Works on a 512 px copy: threshold -> opening -> largest component -> convex hull -> slight erosion."""
    h, w = img_bgr.shape[:2]
    s = 512.0 / max(h, w)
    small = cv2.resize(img_bgr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    g = small.max(axis=2).astype(np.float32)
    thr = max(15.0, 0.08 * float(g.max()))
    m = cv2.morphologyEx((g > thr).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1 or stats[1:, cv2.CC_STAT_AREA].max() < 0.1 * m.size:
        return (0, h, 0, w), np.ones((h, w), np.uint8)          # fallback: keep the whole image
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    pts = cv2.findNonZero((labels == i).astype(np.uint8))
    fov_small = np.zeros_like(m)
    cv2.fillConvexPoly(fov_small, cv2.convexHull(pts), 1)       # fills dark holes inside the retina
    k = max(1, int(round(erode_frac * max(small.shape))))
    fov_small = cv2.erode(fov_small, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    fov = cv2.resize(fov_small, (w, h), interpolation=cv2.INTER_NEAREST)
    ys, xs = np.where(fov_small > 0)
    y0, y1 = int(ys.min() / s), min(h, int(np.ceil((ys.max() + 1) / s)))
    x0, x1 = int(xs.min() / s), min(w, int(np.ceil((xs.max() + 1) / s)))
    return (y0, y1, x0, x1), fov


def resize_to_scale(a, size, interp_down, interp_up):
    """Resize so the longer side (= FOV width for normal fundus photos) equals `size`. Returns the unpadded array."""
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
    """Raw BGR photo -> (square BGR image with black outside the FOV, square FOV mask 0/1, geometry dict)."""
    box, fov = find_fov(img_bgr, erode_frac)
    y0, y1, x0, x1 = box
    img = img_bgr * fov[..., None]
    img = resize_to_scale(img[y0:y1, x0:x1], size, cv2.INTER_AREA, cv2.INTER_LANCZOS4)
    fov_r = resize_to_scale(fov[y0:y1, x0:x1].astype(np.float32), size, cv2.INTER_AREA, cv2.INTER_LINEAR) >= 0.5
    img = img * fov_r[..., None].astype(np.uint8)              # Lanczos ringing outside the FOV -> 0
    geom = dict(box=box, raw_shape=img_bgr.shape[:2], scaled_shape=img.shape[:2])
    return pad_square(img, size), pad_square(fov_r.astype(np.uint8), size), geom


def preprocess_mask(mask, geom, size=1024, min_cov=0.25, return_unpadded=False):
    """Lesion mask -> same crop / scale / padding as its image. Area resampling + coverage threshold keeps
    1-2 px microaneurysms that nearest-neighbour resizing would delete."""
    if mask.shape[:2] != tuple(geom['raw_shape']):
        mask = cv2.resize(mask, (geom['raw_shape'][1], geom['raw_shape'][0]), interpolation=cv2.INTER_NEAREST)
    y0, y1, x0, x1 = geom['box']
    m = (mask[y0:y1, x0:x1] > 0).astype(np.float32)
    r = (resize_to_scale(m, size, cv2.INTER_AREA, cv2.INTER_LINEAR) >= min_cov).astype(np.uint8)
    return (pad_square(r, size), r) if return_unpadded else pad_square(r, size)


def lesions_kept(raw_crop_mask, resized_unpadded):
    """How many lesions (connected components at original resolution) still have >= 1 pixel after resizing."""
    n, labels = cv2.connectedComponents((raw_crop_mask > 0).astype(np.uint8), connectivity=8)
    if n <= 1:
        return 0, 0
    up = cv2.resize(resized_unpadded, (raw_crop_mask.shape[1], raw_crop_mask.shape[0]), interpolation=cv2.INTER_NEAREST)
    kept = np.unique(labels[(up > 0) & (labels > 0)])
    return n - 1, len(kept)


def pack_masks(lesion_masks, fov):
    """lesion_masks: dict name -> 0/1 array (missing classes allowed). Bits 0-3 = LESIONS, bit 7 = FOV."""
    packed = (fov > 0).astype(np.uint8) << FOV_BIT
    for i, les in enumerate(LESIONS):
        if les in lesion_masks:
            packed |= (lesion_masks[les] > 0).astype(np.uint8) << i
    return packed


def unpack_masks(packed):
    """-> (lesions float32 [4, H, W], fov uint8 [H, W])"""
    les = np.stack([(packed >> i) & 1 for i in range(len(LESIONS))]).astype(np.float32)
    return les, ((packed >> FOV_BIT) & 1).astype(np.uint8)


# ---------------------------------------------------------------- colour (applied when loading, not cached)
def apply_clahe(img_rgb, fov=None, clip=2.0, grid=8):
    """CLAHE on the L channel of LAB: evens out illumination and sharpens small dark lesions, keeps colour."""
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(lab[..., 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    if fov is not None:
        out = out * fov[..., None].astype(np.uint8)
    return out


def ben_graham(img_rgb, fov=None, sigma_frac=1 / 30):
    """Local-contrast normalisation (Kaggle 2015 winner): 4*img - 4*GaussianBlur(img) + 128.
    The blur is averaged over FOV pixels only (normalised convolution); a plain blur mixes in the black border
    and paints a bright ring around the retina edge."""
    img = img_rgb.astype(np.float32)
    f = (img_rgb.max(axis=2) > 0 if fov is None else fov > 0).astype(np.float32)
    sigma = sigma_frac * max(img_rgb.shape[:2])
    blur = cv2.GaussianBlur(img * f[..., None], (0, 0), sigma) / np.maximum(cv2.GaussianBlur(f, (0, 0), sigma), 1e-3)[..., None]
    out = np.clip(4 * img - 4 * blur + 128, 0, 255).astype(np.uint8)
    return out * f[..., None].astype(np.uint8)


def color_transform(img_rgb, fov=None, mode='clahe'):
    if mode == 'clahe':
        return apply_clahe(img_rgb, fov)
    if mode == 'ben':
        return ben_graham(img_rgb, fov)
    return img_rgb


# ---------------------------------------------------------------- hashing
def phash(img_bgr):
    """64-bit perceptual hash (DCT of a 32x32 grey thumbnail) as 8 packed bytes."""
    g = cv2.cvtColor(cv2.resize(img_bgr, (32, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    d = cv2.dct(g.astype(np.float32))[:8, :8].flatten()
    return np.packbits(d > np.median(d[1:]))


# ---------------------------------------------------------------- one record end-to-end
def process_record(rec, size, cache_dir, min_cov=0.25, erode_frac=0.005, jpeg_quality=95):
    """Read one raw image (+ its lesion masks), write the cached image and packed mask, return statistics."""
    from pathlib import Path
    key = rec['key']
    out = dict(key=key, ok=False)
    raw = cv2.imread(rec['src'], cv2.IMREAD_COLOR)
    if raw is None or raw.size == 0:
        out['error'] = 'unreadable'
        return out
    img, fov, geom = preprocess_image(raw, size, erode_frac)
    lesion_masks = {}
    for les in LESIONS:
        mp = rec['masks'].get(les)
        if not mp:
            continue
        m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        sq, small = preprocess_mask(m, geom, size, min_cov, return_unpadded=True)
        lesion_masks[les] = sq
        out[f'px_{les}'] = int(sq.sum())
        if les == 'MA':                          # how many microaneurysms survive the downscale?
            y0, y1, x0, x1 = geom['box']
            if m.shape[:2] != tuple(geom['raw_shape']):
                m = cv2.resize(m, (geom['raw_shape'][1], geom['raw_shape'][0]), interpolation=cv2.INTER_NEAREST)
            crop = (m[y0:y1, x0:x1] > 0).astype(np.uint8)
            near = resize_to_scale(crop, size, cv2.INTER_NEAREST, cv2.INTER_NEAREST)
            out['MA_n'], out['MA_kept_area'] = lesions_kept(crop, small)
            out['MA_kept_nearest'] = lesions_kept(crop, near)[1]
    cv2.imwrite(str(Path(cache_dir) / f'{key}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    cv2.imwrite(str(Path(cache_dir) / f'{key}_mask.png'), pack_masks(lesion_masks, fov))
    fov_bool = fov > 0
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    out.update(ok=True, raw_h=raw.shape[0], raw_w=raw.shape[1],
               fov_frac_raw=float((geom['box'][1] - geom['box'][0]) * (geom['box'][3] - geom['box'][2])) / (raw.shape[0] * raw.shape[1]),
               fov_px=int(fov_bool.sum()),
               brightness=float(grey[fov_bool].mean()) if fov_bool.any() else 0.0,
               sharpness=float(cv2.Laplacian(grey, cv2.CV_32F)[fov_bool].var()) if fov_bool.any() else 0.0,
               valid=[les in lesion_masks for les in LESIONS],
               phash=phash(img))
    return out


def dup_features(path, side=512):
    """Duplicate-check features, same as the team EDA and B1: FOV crop -> pHash, dHash (imagehash definitions)
    + vessel-pattern (high-pass) thumbnail, standardised so that dot / 1024 = correlation."""
    from PIL import Image
    import scipy.fftpack as fp
    with Image.open(path) as im:
        im = im.convert('RGB'); s = side / max(im.size)
        im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.BILINEAR)
    a = np.asarray(im); ys, xs = np.where(a.max(axis=2) > 15)
    crop = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)) if len(xs) else im
    g = crop.convert('L')
    p = np.asarray(g.resize((32, 32), Image.LANCZOS), np.float64)
    d = fp.dct(fp.dct(p, axis=0), axis=1)[:8, :8]
    ph = np.packbits((d > np.median(d)).ravel())
    q = np.asarray(g.resize((9, 8), Image.LANCZOS), np.float64)
    dh = np.packbits((q[:, 1:] > q[:, :-1]).ravel())
    gc = np.asarray(g.resize((128, 128), Image.BILINEAR), np.float32)
    inner = cv2.erode((gc > 15).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0       # drop the FOV rim
    hp = (gc - cv2.GaussianBlur(gc, (0, 0), 6)) * inner                                   # vessels, not illumination
    t = cv2.resize(hp, (32, 32), interpolation=cv2.INTER_AREA).ravel()
    return ph, dh, ((t - t.mean()) / (t.std() + 1e-6)).astype(np.float32)
