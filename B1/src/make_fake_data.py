"""Build a tiny fake FGADR + DDR folder (same layout as the real data) to test the notebooks without the real datasets.
Usage: python make_fake_data.py <out_dir>"""
import sys, csv, random
from pathlib import Path
import numpy as np, cv2

out = Path(sys.argv[1]); rng = np.random.default_rng(0); random.seed(0)
LES = {"MA": "lesion_microaneurysms_mask", "HE": "lesion_hemorrhages_mask", "EX": "lesion_hard_exudates_mask", "SE": "lesion_soft_exudates_mask"}

def fundus(h, w, grade):
    """Orange disc on black + random lesions; returns image and lesion masks (0/255)."""
    img = np.zeros((h, w, 3), np.uint8)
    cy, cx = h // 2 + int(rng.integers(-h // 20, h // 20)), w // 2 + int(rng.integers(-w // 20, w // 20))
    r = int(min(h, w) * rng.uniform(0.38, 0.45))
    col = tuple(int(c) for c in rng.integers([25, 60, 140], [60, 110, 220]))
    cv2.circle(img, (cx, cy), r, col, -1)                               # BGR orange-ish retina, varies per photo
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    illum = 0.6 + 0.5 * (1 + np.sin(rng.uniform(0.5, 3) * (xx / w * np.cos(rng.uniform(0, 6.3)) + yy / h * np.sin(rng.uniform(0, 6.3))) * 3.1 + rng.uniform(0, 6.3))) / 2
    img = np.clip(img * illum[..., None], 0, 255).astype(np.uint8)      # uneven illumination -> distinct pHash per photo
    img = cv2.add(img, rng.integers(0, 25, img.shape, dtype=np.uint8) * (img > 0))
    for _ in range(8):                                                   # vessels
        a = rng.uniform(0, 2 * np.pi)
        cv2.line(img, (cx, cy), (int(cx + r * np.cos(a)), int(cy + r * np.sin(a))), (30, 40, 120), 3)
    masks = {k: np.zeros((h, w), np.uint8) for k in LES}
    for les, n, size, col in [("MA", 6, 3, (20, 20, 90)), ("HE", 3, 12, (10, 10, 110)), ("EX", 4, 6, (120, 220, 230)), ("SE", 1, 18, (200, 220, 220))]:
        for _ in range(rng.integers(0, n * (grade + 1) // 2 + 1)):
            a, d = rng.uniform(0, 2 * np.pi), rng.uniform(0, r * 0.8)
            p = (int(cx + d * np.cos(a)), int(cy + d * np.sin(a)))
            cv2.circle(img, p, size, col, -1); cv2.circle(masks[les], p, size, 255, -1)
    return img, masks

# ---- FGADR: image/, lesion_*_mask/, metadata.csv  (1024 x 1024, like the shared folder)
fg = out / "FGADR" / "fgadr_extracted"
for d in ["image", *LES.values()]: (fg / d).mkdir(parents=True, exist_ok=True)
sev = ["none", "mild", "moderate", "severe", "proliferative"]
with open(fg / "metadata.csv", "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["sample_id", "image_path", "severity"] + [f"{d}_path" for d in LES.values()])
    for i in range(40):
        g = i % 5; img, masks = fundus(1024, 1024, g); sid = f"{i:04d}"
        cv2.imwrite(str(fg / "image" / f"{sid}.png"), img)
        for k, d in LES.items(): cv2.imwrite(str(fg / d / f"{sid}.png"), masks[k])
        wr.writerow([sid, f"image/{sid}.png", sev[g]] + [f"{d}/{sid}.png" for d in LES.values()])

# ---- DDR: DR_grading/{train,valid,test}/ + *.txt, lesion_segmentation/{train,valid,test}/{image,label/XX}/
ddr = out / "DDR"
names = {}
for sp, n in [("train", 60), ("valid", 30), ("test", 30)]:
    (ddr / "DR_grading" / sp).mkdir(parents=True, exist_ok=True)
    lines = []
    for i in range(n):
        g = i % 6; stem = f"20170{sp[:2]}{i:03d}"
        img, masks = fundus(900, 1200, min(g, 4))
        cv2.imwrite(str(ddr / "DR_grading" / sp / f"{stem}.jpg"), img)
        names[stem] = (sp, img, masks, g); lines.append(f"{stem}.jpg {g}")
    (ddr / "DR_grading" / f"{sp}.txt").write_text("\n".join(lines))
# lesion-segmentation photos: copies of some graded photos (split taken from a different grading split, like the real data)
seg_split = {"train": "train", "valid": "valid", "test": "tet"}
stems = [s for s, v in names.items() if v[3] in (1, 2, 3, 4)]
for j, stem in enumerate(stems[:36]):
    sp = ["train", "valid", "test"][j % 3]; folder = ddr / "lesion_segmentation" / seg_split[sp]
    _, img, masks, _ = names[stem]
    (folder / "image").mkdir(parents=True, exist_ok=True); cv2.imwrite(str(folder / "image" / f"{stem}.jpg"), img)
    for k in LES:
        (folder / "label" / k).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / "label" / k / f"{stem}.tif"), masks[k])
print("fake data written to", out)
