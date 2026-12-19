# %% [markdown]
# # Final step: M2 (3-seed ensemble + TTA) on the DDR test set and on IDRiD
#
# **Model:** M2 (multi-task, learned task weights), picked on **validation** (best mean validation score
# QWK-tuned + mean AP: M2 1.486, M3 1.485, M1 1.479; ties go to the simplest model). Weights:
# `M2/runs/M2_fb57dfed02/uw_s42|43|44/best.pt`.
#
# **Everything is fixed on DDR validation before any test photo is seen:**
#
# | Choice | How |
# |---|---|
# | Grading TTA for the ensemble | `flip4`, chosen on DDR val by the M2 notebook (`ensemble_preds.npz`) |
# | Grading decision rules | QWK cut-points and macro-F1 class weights, tuned on the DDR val ensemble (2,385 photos) |
# | Segmentation TTA for the ensemble | chosen here on DDR val (149 photos) by ensemble mean AP among none / hflip / flip4 |
# | Dice thresholds | Dice-optimal per lesion on the DDR val ensemble |
#
# **Test sets (each scored once):** DDR test (3,751 grading photos, the same as M1/M2/B1; 225 segmentation photos) and
# **IDRiD official test parts** (103 graded photos, 27 photos with lesion masks). IDRiD is never used for training or
# for any choice: the DDR-validation rules and thresholds are applied unchanged. IDRiD photos go through exactly the
# DDR pipeline (B2's FOV crop to 1024 px, CLAHE).
#
# Run in WSL with the project kernel. About 15–20 min on the laptop GPU; nothing is trained. `FINAL_SMOKE=1` runs a
# tiny version into a separate folder.

# %%
import os, sys, json, time, glob, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, cv2
import segmentation_models_pytorch as smp
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
import matplotlib.pyplot as plt

ROOT = os.environ.get('DR_ROOT', '/mnt/d/Kolya/Tasks/DR-project')
sys.path.insert(0, f'{ROOT}/shared'); sys.path.insert(0, f'{ROOT}/B2')
import decision_rules as DR
import ddr_preprocess as DP

SMOKE = os.environ.get('FINAL_SMOKE', '0') == '1'
M2 = f'{ROOT}/M2/runs/M2_fb57dfed02'
SEEDS = [42, 43, 44]
B2_CACHE = os.path.expanduser('~/b2_cache/s1024')                  # DDR images + packed masks (same as M1/M2)
IDRID = f'{ROOT}/data/IDRiD'
IDRID_CACHE = os.path.expanduser('~/idrid_cache/s1024')            # IDRiD after B2's preprocessing (made once here)
OUT = f'{ROOT}/Final/results_M2' + ('_smoke' if SMOKE else '')
os.makedirs(OUT, exist_ok=True); os.makedirs(IDRID_CACHE, exist_ok=True)
LES = ['MA', 'HE', 'EX', 'SE']
VIEWS = [(), (3,), (2,), (2, 3)]                                   # flips: none, horizontal, vertical, both
TTA = {'none': [0], 'hflip': [0, 1], 'flip4': [0, 1, 2, 3]}        # which of VIEWS each TTA option averages
DEV = 'cuda'; AMP = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
torch.backends.cudnn.benchmark = True
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)
NW = min(6, max(1, len(os.sched_getaffinity(0)) - 2)); PF = dict(multiprocessing_context='fork')
print('GPU', torch.cuda.get_device_name(0), '| AMP', AMP, '| output', OUT, '| smoke', SMOKE)

# %% [markdown]
# ## 1. M2's three models
# Same network as the M2 notebook (EfficientNet-B3 U-Net, grading head on the pretrained 1536-channel conv head, the two
# learned task log-variances). Loaded strictly from the EMA weights; the stored fingerprint must be M2's.

# %%
class M2Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = smp.Unet('efficientnet-b3', encoder_weights=None, in_channels=3, classes=4, activation=None)
        self.feat_ch = self.base.encoder._conv_head.out_channels
        self.drop = nn.Dropout(0.3); self.fc = nn.Linear(2 * self.feat_ch, 5)
        self.log_var = nn.Parameter(torch.zeros(2))
    def forward(self, x, grade=True, seg=True):
        feats = self.base.encoder(x); out = {}
        if grade:
            enc = self.base.encoder; f = enc._swish(enc._bn1(enc._conv_head(feats[-1])))
            z = torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1).float()
            with torch.autocast('cuda', enabled=False): out['g'] = self.fc(self.drop(z))
        if seg:
            try: d = self.base.decoder(feats)
            except TypeError: d = self.base.decoder(*feats)
            out['s'] = self.base.segmentation_head(d)
        return out

FP = os.path.basename(M2).split('_')[1]
models = []
for s in SEEDS:
    ck = torch.load(f'{M2}/uw_s{s}/best.pt', map_location='cpu', weights_only=True)
    assert ck['fp'] == FP, f'seed {s}: checkpoint fingerprint {ck["fp"]} is not M2 {FP}'
    m = M2Net(); m.load_state_dict(ck['ema'], strict=True)
    models.append(m.to(DEV).to(memory_format=torch.channels_last).eval())
    print(f'seed {s}: best epoch {ck["epoch"]}, val QWK(tuned) {ck["val_qwk_tuned"]:.4f}, val mAP {ck["val_map"]:.4f}')

# %% [markdown]
# ## 2. Prediction helpers
# One forward pass per model and flip; every TTA option is an average of some of those passes, so all options come from
# the same computation. Grading: softmax averaged over seeds and flips. Segmentation: sigmoid maps averaged over seeds and
# flips, turned into 8-bit probabilities and per-photo histograms (the same pooled-AP definition as B2/B2F/M1/M2).

# %%
def prep(rgb_u8, fov_u8):
    x = torch.from_numpy(rgb_u8).to(DEV).permute(0, 3, 1, 2).float()
    x = ((x / 255. - MEAN) / STD) * fov_u8.to(DEV)[:, None].float()
    return x.contiguous(memory_format=torch.channels_last)

@torch.no_grad()
def run_views(x, grade, seg):
    # -> grading softmax [len(VIEWS), B, 5] and seg probabilities [len(VIEWS), B, 4, H, W], each averaged over the seeds
    G, S = [], []
    for v in VIEWS:
        xv = x.flip(v) if v else x; g = s = 0
        for m in models:
            with torch.autocast('cuda', dtype=AMP):
                o = m(xv, grade, seg)
            if grade: g = g + F.softmax(o['g'].float(), 1)
            if seg:
                p = torch.sigmoid(o['s'].float()); s = s + (p.flip(v) if v else p)
        if grade: G.append(g / len(models))
        if seg: S.append(s / len(models))
    return (torch.stack(G) if grade else None), (torch.stack(S) if seg else None)

def seg_hist(q, target, fov):
    # q uint8 [B,4,H,W]; all lesions valid (DDR and IDRiD masks are complete) -> pos/neg histograms [B,4,256]
    m = fov[:, None].bool().expand_as(q); t = target > 0
    pos = torch.zeros(q.shape[0], 4, 256, dtype=torch.float64, device=q.device); neg = torch.zeros_like(pos)
    for b in range(q.shape[0]):
        for c in range(4):
            qc = q[b, c][m[b, c]].long(); tc = t[b, c][m[b, c]]
            pos[b, c] = torch.bincount(qc[tc], minlength=256).double(); neg[b, c] = torch.bincount(qc[~tc], minlength=256).double()
    return pos, neg

def seg_metrics(pos, neg, thr=None):
    # pooled over photos; positive iff q >= threshold; Dice-optimal threshold when thr is None (used on DDR val only)
    pos, neg = np.asarray(pos).sum(0), np.asarray(neg).sum(0); res, aps, thr_out = {}, [], []
    for c, les in enumerate(LES):
        Pc = np.cumsum(pos[c][::-1]); Nc = np.cumsum(neg[c][::-1]); tot = Pc[-1]
        if tot == 0: res[les] = dict(ap=np.nan, dice=np.nan); thr_out.append(255); continue
        prec = Pc / np.maximum(Pc + Nc, 1); rec = Pc / tot; ap = float((np.diff(rec, prepend=0) * prec).sum())
        k = int(np.argmax(2 * Pc / (Pc + Nc + tot))) if thr is None else 255 - int(thr[c])
        tp, fp = Pc[k], Nc[k]; fn = tot - tp
        res[les] = dict(ap=ap, dice=float(2 * tp / max(2 * tp + fp + fn, 1))); aps.append(ap); thr_out.append(255 - k)
    res['mean_ap'] = float(np.mean(aps)); res['mean_dice'] = float(np.nanmean([res[l]['dice'] for l in LES])); res['thr'] = thr_out
    return res

class CachedDS(Dataset):
    # images (+ packed masks) from a 1024 px cache: bit 7 = FOV, bits 0-3 = MA/HE/EX/SE
    def __init__(self, cache, keys): self.cache, self.keys = cache, list(keys)
    def __len__(self): return len(self.keys)
    def __getitem__(self, i):
        k = self.keys[i]
        img = cv2.imread(f'{self.cache}/{k}.jpg'); pk = cv2.imread(f'{self.cache}/{k}_mask.png', cv2.IMREAD_UNCHANGED)
        assert img is not None and pk is not None, k
        fov = ((pk >> 7) & 1).astype(np.uint8); tgt = np.stack([(pk >> c) & 1 for c in range(4)]).astype(np.uint8)
        rgb = DP.color_transform(np.ascontiguousarray(img[..., ::-1]), fov, 'clahe')
        return rgb, fov, tgt

def predict(cache, keys, grade, seg, bs=2, desc=''):
    dl = DataLoader(CachedDS(cache, keys), batch_size=bs, shuffle=False, num_workers=NW, **PF)
    G, H = [], {t: ([], []) for t in TTA}
    for rgb, fov, tgt in tqdm(dl, desc=desc, leave=False):
        g, s = run_views(prep(rgb.numpy(), fov), grade, seg)
        if grade: G.append(g.cpu().numpy())
        if seg:
            fov_d, tgt_d = fov.to(DEV), tgt.to(DEV)
            for t, idx in TTA.items():
                hp, hn = seg_hist((s[idx].mean(0) * 255).round().byte(), tgt_d, fov_d); H[t][0].append(hp.cpu().numpy()); H[t][1].append(hn.cpu().numpy())
    Gv = np.concatenate(G, 1).astype(np.float64) if grade else None                   # [views, N, 5]
    Hs = {t: (np.concatenate(a), np.concatenate(b)) for t, (a, b) in H.items()} if seg else None
    return Gv, Hs

def grading_metrics(y, pred, P):
    from sklearn.metrics import recall_score, confusion_matrix, roc_auc_score
    y, pred = np.asarray(y, int), np.asarray(pred, int); rt, rp = y >= 2, pred >= 2
    return dict(n=len(y), qwk=float(DR.qwk(y, pred)), macro_f1=float(DR.macro_f1(y, pred)), acc=float((y == pred).mean()),
                recall=recall_score(y, pred, labels=range(5), average=None, zero_division=0).tolist(),
                cm=confusion_matrix(y, pred, labels=range(5)).tolist(),
                ref_sens=float((rp & rt).sum() / max(rt.sum(), 1)), ref_spec=float((~rp & ~rt).sum() / max((~rt).sum(), 1)),
                ref_auc=float(roc_auc_score(rt, P @ np.arange(5))) if 0 < rt.sum() < len(y) else float('nan'))

def boot_ci(y, pred, f, B=2000, seed=0):
    r = np.random.default_rng(seed); v = [f(y[i], pred[i]) for i in (r.integers(0, len(y), len(y)) for _ in range(B))]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

def seg_boot_ci(pos, neg, B=1000, seed=0):
    r = np.random.default_rng(seed); n = len(pos)
    v = [seg_metrics(pos[i], neg[i], [128] * 4)['mean_ap'] for i in (r.integers(0, n, n) for _ in range(B))]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

# %% [markdown]
# ## 3. Fix everything on DDR validation
# Grading: the M2 3-seed ensemble on DDR val with its validation-chosen TTA (`flip4`), both decision rules tuned there.
# Segmentation: ensemble TTA and Dice thresholds chosen on the 149 DDR val photos.

# %%
E = np.load(f'{M2}/ensemble_preds.npz', allow_pickle=True)
G_TTA = str(E['tta']); Pv, yv = E['P_val'], E['y_val']
CUT = DR.tune_cutpoints_qwk(Pv, yv); CW = DR.tune_class_weights_f1(Pv, yv)
assert (DR.apply_cutpoints(E['P_test'], CUT) == E['pred_qwk_rule']).all(), 'cut-points differ from the M2 notebook'
print('grading TTA:', G_TTA, '| cut-points:', np.round(CUT, 4), '| class weights:', np.round(CW, 4))

seg_val_keys = list(np.load(f'{M2}/uw_s42/seghist_val_none.npz')['keys'])
seg_test_keys = list(np.load(f'{M2}/uw_s42/seghist_test_none.npz')['keys'])
if SMOKE: seg_val_keys, seg_test_keys = seg_val_keys[:6], seg_test_keys[:6]
t0 = time.time(); _, Hv = predict(B2_CACHE, seg_val_keys, grade=False, seg=True, desc='DDR val seg')
val_seg = {t: seg_metrics(*Hv[t]) for t in TTA}
S_TTA = max(TTA, key=lambda t: val_seg[t]['mean_ap']); THR = val_seg[S_TTA]['thr']
display(pd.DataFrame({t: {**{l: r[l]['ap'] for l in LES}, 'mean AP': r['mean_ap']} for t, r in val_seg.items()}).T.round(4))
print(f'segmentation TTA chosen on DDR val: {S_TTA} | Dice thresholds (0-255): {THR} | {time.time() - t0:.0f} s')
json.dump(dict(model='M2', fingerprint=FP, seeds=SEEDS, grading_tta=G_TTA, cutpoints=np.asarray(CUT).tolist(),
               class_weights=np.asarray(CW).tolist(), seg_tta=S_TTA, seg_thresholds=THR,
               seg_val={t: {k: v for k, v in r.items() if k != 'thr'} for t, r in val_seg.items()}),
          open(f'{OUT}/choices_from_ddr_val.json', 'w'), indent=1, default=float)

# %% [markdown]
# ## 4. DDR test
# Grading: the M2 ensemble predictions saved by the M2 notebook (same 3,751 photos as B1/M1), scored with the rules above,
# with 95 % bootstrap intervals. Segmentation: the 225 test photos with the val-chosen TTA and thresholds.

# %%
yt, Pt = E['y_test'], E['P_test']
ddr_g = {}
for rule, pred in (('QWK cut-points', DR.apply_cutpoints(Pt, CUT)), ('macro-F1 class weights', DR.apply_class_weights(Pt, CW))):
    g = grading_metrics(yt, pred, Pt); g['qwk_ci'] = boot_ci(yt, pred, DR.qwk); g['macro_f1_ci'] = boot_ci(yt, pred, DR.macro_f1)
    ddr_g[rule] = g
display(pd.DataFrame({r: {'QWK': f"{g['qwk']:.3f} [{g['qwk_ci'][0]:.3f}, {g['qwk_ci'][1]:.3f}]",
                          'macro F1': f"{g['macro_f1']:.3f} [{g['macro_f1_ci'][0]:.3f}, {g['macro_f1_ci'][1]:.3f}]",
                          'accuracy': round(g['acc'], 3), 'referable sens / spec': f"{g['ref_sens']:.3f} / {g['ref_spec']:.3f}",
                          'referable AUC': round(g['ref_auc'], 3), 'recall per grade 0-4': np.round(g['recall'], 2).tolist()}
                      for r, g in ddr_g.items()}).T)

t0 = time.time(); _, Ht = predict(B2_CACHE, seg_test_keys, grade=False, seg=True, desc='DDR test seg')
ddr_s = seg_metrics(*Ht[S_TTA], THR); ddr_s['mean_ap_ci'] = seg_boot_ci(*Ht[S_TTA]); ddr_s['tta'] = S_TTA
ddr_s_none = seg_metrics(*Ht['none'], val_seg['none']['thr'])
b2f = json.load(open(f'{ROOT}/B2/runs/eval_test/final_row.json'))['final_row']['B2F']['test_AP']
display(pd.DataFrame({'M2 final (3 seeds + ' + S_TTA + ')': [ddr_s[l]['ap'] for l in LES] + [ddr_s['mean_ap']],
                      'M2 ensemble, no TTA': [ddr_s_none[l]['ap'] for l in LES] + [ddr_s_none['mean_ap']],
                      'B2F final row (3 seeds + TTA)': [b2f[l] for l in LES] + [b2f['mean']]}, index=LES + ['mean AP']).round(4))
print(f"M2 mean AP {ddr_s['mean_ap']:.4f} 95% CI {np.round(ddr_s['mean_ap_ci'], 4).tolist()} | mean Dice {ddr_s['mean_dice']:.4f} | {time.time() - t0:.0f} s")

# %% [markdown]
# ## 5. IDRiD: preprocessing (official test parts)
# B. Disease Grading `b. Testing Set` (103 photos) and A. Segmentation `b. Testing Set` (27 photos), through B2's
# `preprocess_image` (FOV crop, 1024 px) and `preprocess_mask` (same geometry; area resampling keeps small
# microaneurysms). A missing mask file means that lesion is absent in the photo (IDRiD convention) -> all-zero mask.
# Written once to `~/idrid_cache/s1024` in the DDR cache format.

# %%
GR = f'{IDRID}/B. Disease Grading'; SG = f'{IDRID}/A. Segmentation'
lab = pd.read_csv(f'{GR}/2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv')
lab = lab.loc[:, ~lab.columns.str.startswith('Unnamed')].dropna(how='all')
lab['stem'] = lab['Image name'].astype(str).str.strip(); lab['grade'] = lab['Retinopathy grade'].astype(int)
assert len(lab) == 103 and lab.grade.between(0, 4).all()
seg_stems = sorted(os.path.splitext(f)[0] for f in os.listdir(f'{SG}/1. Original Images/b. Testing Set'))
assert len(seg_stems) == 27
if SMOKE: lab, seg_stems = lab.iloc[:6], seg_stems[:4]
LES_DIR = {'MA': '1. Microaneurysms', 'HE': '2. Haemorrhages', 'EX': '3. Hard Exudates', 'SE': '4. Soft Exudates'}

def cache_idrid(key, src, masks):
    if os.path.exists(f'{IDRID_CACHE}/{key}.jpg') and os.path.exists(f'{IDRID_CACHE}/{key}_mask.png'): return
    raw = cv2.imread(src, cv2.IMREAD_COLOR); assert raw is not None, src
    img, fov, geom = DP.preprocess_image(raw, 1024)
    lm = {}
    for les, p in masks.items():
        if p is None: lm[les] = np.zeros((1024, 1024), np.uint8); continue           # lesion absent
        m = cv2.imread(p, cv2.IMREAD_GRAYSCALE); assert m is not None, p
        lm[les] = DP.preprocess_mask(m, geom, 1024)
    cv2.imwrite(f'{IDRID_CACHE}/{key}.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(f'{IDRID_CACHE}/{key}_mask.png', DP.pack_masks(lm, fov))

t0 = time.time()
for st in tqdm(lab.stem, desc='IDRiD grading photos'):
    cache_idrid(f'ig_{st}', f'{GR}/1. Original Images/b. Testing Set/{st}.jpg', {})
for st in tqdm(seg_stems, desc='IDRiD segmentation photos'):
    mk = {}
    for les, d in LES_DIR.items():
        p = f'{SG}/2. All Segmentation Groundtruths/b. Testing Set/{d}/{st}_{les}.tif'; mk[les] = p if os.path.exists(p) else None
    cache_idrid(f'is_{st}', f'{SG}/1. Original Images/b. Testing Set/{st}.jpg', mk)
print(f'IDRiD cache ready ({time.time() - t0:.0f} s): {len(lab)} grading + {len(seg_stems)} segmentation photos')
ex = cv2.imread(f'{IDRID_CACHE}/ig_{lab.stem.iloc[0]}.jpg')
fig, ax = plt.subplots(1, 2, figsize=(8, 4))
ax[0].imshow(ex[..., ::-1]); ax[0].set_title('IDRiD after FOV crop (1024 px)')
ex2 = cv2.imread(f'{B2_CACHE}/{seg_test_keys[0]}.jpg'); ax[1].imshow(ex2[..., ::-1]); ax[1].set_title('DDR, same pipeline')
for a in ax: a.axis('off')
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 6. IDRiD results (external test, scored once with the DDR-validation choices)

# %%
t0 = time.time()
Gi, _ = predict(IDRID_CACHE, [f'ig_{s}' for s in lab.stem], grade=True, seg=False, bs=4, desc='IDRiD grading')
Pi = Gi[TTA[G_TTA]].mean(0); yi = lab.grade.to_numpy()
id_g = {}
for rule, pred in (('QWK cut-points', DR.apply_cutpoints(Pi, CUT)), ('macro-F1 class weights', DR.apply_class_weights(Pi, CW))):
    g = grading_metrics(yi, pred, Pi); g['qwk_ci'] = boot_ci(yi, pred, DR.qwk); g['macro_f1_ci'] = boot_ci(yi, pred, DR.macro_f1)
    id_g[rule] = g
print(f'IDRiD grading ({len(yi)} photos, grades {np.bincount(yi, minlength=5).tolist()}):')
display(pd.DataFrame({r: {'QWK': f"{g['qwk']:.3f} [{g['qwk_ci'][0]:.3f}, {g['qwk_ci'][1]:.3f}]",
                          'macro F1': f"{g['macro_f1']:.3f} [{g['macro_f1_ci'][0]:.3f}, {g['macro_f1_ci'][1]:.3f}]",
                          'accuracy': round(g['acc'], 3), 'referable sens / spec': f"{g['ref_sens']:.3f} / {g['ref_spec']:.3f}",
                          'referable AUC': round(g['ref_auc'], 3), 'recall per grade 0-4': np.round(g['recall'], 2).tolist()}
                      for r, g in id_g.items()}).T)

_, Hi = predict(IDRID_CACHE, [f'is_{s}' for s in seg_stems], grade=False, seg=True, desc='IDRiD seg')
id_s = seg_metrics(*Hi[S_TTA], THR); id_s['mean_ap_ci'] = seg_boot_ci(*Hi[S_TTA]); id_s['tta'] = S_TTA
display(pd.DataFrame({'IDRiD (27 photos)': {**{f'AP {l}': id_s[l]['ap'] for l in LES}, 'mean AP': id_s['mean_ap'],
                                            **{f'Dice {l}': id_s[l]['dice'] for l in LES}, 'mean Dice': id_s['mean_dice']},
                      'DDR test (225 photos)': {**{f'AP {l}': ddr_s[l]['ap'] for l in LES}, 'mean AP': ddr_s['mean_ap'],
                                                **{f'Dice {l}': ddr_s[l]['dice'] for l in LES}, 'mean Dice': ddr_s['mean_dice']}}).round(4))
print(f"IDRiD mean AP 95% CI {np.round(id_s['mean_ap_ci'], 4).tolist()} | {time.time() - t0:.0f} s")
pd.DataFrame(dict(image=lab['Image name'], grade=yi, pred_qwk_rule=DR.apply_cutpoints(Pi, CUT), pred_f1_rule=DR.apply_class_weights(Pi, CW),
                  **{f'p{k}': Pi[:, k] for k in range(5)})).to_csv(f'{OUT}/idrid_grading_predictions.csv', index=False)

# %% [markdown]
# ## 7. Confusion matrices and saved summary

# %%
fig, ax = plt.subplots(2, 2, figsize=(11, 10))
for row, (name, res) in enumerate((('DDR test', ddr_g), ('IDRiD test', id_g))):
    for col, (rule, g) in enumerate(res.items()):
        cm = np.array(g['cm']); a_ = ax[row, col]; a_.imshow(cm, cmap='Blues')
        for i in range(5):
            for j in range(5): a_.text(j, i, cm[i, j], ha='center', va='center', color='white' if cm[i, j] > cm.max() / 2 else 'black')
        a_.set(xticks=range(5), yticks=range(5), xlabel='predicted', ylabel='true', title=f'M2 final, {name}, {rule}\nQWK {g["qwk"]:.3f} | macro F1 {g["macro_f1"]:.3f}')
plt.tight_layout(); plt.savefig(f'{OUT}/M2_final_confusion.png', dpi=130); plt.show()

json.dump(dict(model='M2 (3 seeds: 42, 43, 44)', fingerprint=FP, choices='choices_from_ddr_val.json',
               ddr_test=dict(grading=ddr_g, segmentation=ddr_s, segmentation_no_tta=ddr_s_none, b2f_final_row=b2f),
               idrid_test=dict(grading=id_g, segmentation=id_s, photos=dict(grading=len(yi), segmentation=len(seg_stems)))),
          open(f'{OUT}/M2_final_summary.json', 'w'), indent=1, default=float)
print('saved', OUT)
