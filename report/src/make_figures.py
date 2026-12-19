"""Figures for the final report, made only from saved results (no training, no GPU).
Run in WSL from the repo root:  ~/venvs/dr-project/bin/python report/src/make_figures.py
Writes report/figures/*.pdf|png and report/figures/numbers.json (every number the figures show)."""
import os, sys, json, glob, numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.environ.get('DR_ROOT', '/mnt/d/Kolya/Tasks/DR-project'); os.chdir(ROOT)
sys.path.insert(0, 'shared'); sys.path.insert(0, 'B2'); import decision_rules as DR; import ddr_preprocess as DP
OUT = 'report/figures'; os.makedirs(OUT, exist_ok=True)
M1, M2, M3 = 'M1/runs/M1_602e38d5a9', 'M2/runs/M2_fb57dfed02', 'M3/runs/M3_8b41643269'
B1R = 'B1/DR_B1_out/experiments/DDR+FGADR_weights0.5_1024px_clahe_aug-v2-conservative_geom-v2_9688be3394/runs'
RUNS = {'M1': [f'{M1}/lam1.0_s{s}' for s in (42, 43, 44)], 'M2': [f'{M2}/uw_s{s}' for s in (42, 43, 44)], 'M3': [f'{M3}/m3_s{s}' for s in (42, 43, 44)]}
LES = ['MA', 'HE', 'EX', 'SE']
# reference categorical palette, fixed order (blue, orange, aqua, yellow); text stays in text inks
C = ['#257de0', '#f47230', '#00b894', '#f2a600']; INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'legend.fontsize': 7, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'text.color': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True, 'pdf.fonttype': 42,
                     'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'legend.frameon': False})
NUM = {}
PREV = os.environ.get('FIG_PREVIEW')            # optional: also write PNG previews to this folder
_save = plt.savefig
def _savefig(path, **kw):
    _save(path, **kw)
    if PREV and path.endswith('.pdf'): os.makedirs(PREV, exist_ok=True); _save(f'{PREV}/{os.path.basename(path)[:-4]}.png', dpi=130)
plt.savefig = _savefig
COL1, COL2 = 3.45, 7.1      # IEEE column / page widths in inches

# ---------- 1. data overview ----------
sp = pd.read_csv('shared/M1_split.csv', dtype={'stem': str})
g = sp[sp.task == 'grading']
fig, ax = plt.subplots(1, 2, figsize=(COL2, 1.9), gridspec_kw=dict(width_ratios=[1.15, 1]))
sets = [('train', 'Train (DDR+FGADR)'), ('val', 'Validation (DDR)'), ('test', 'Test (DDR)')]
x = np.arange(5); w = 0.26
for i, (s, lab) in enumerate(sets):
    cnt = np.bincount(g[g.split == s].grade.astype(int), minlength=6)[:5]; pct = 100 * cnt / cnt.sum()
    NUM[f'grade_counts_{s}'] = cnt.tolist()
    ax[0].bar(x + (i - 1) * w, pct, w - 0.03, color=C[i], label=f'{lab}, n={cnt.sum():,}')
ax[0].set(xticks=x, xticklabels=['0 No DR', '1 Mild', '2 Moderate', '3 Severe', '4 PDR'], ylabel='% of photos', title='(a) DR grade distribution (grading split)')
ax[0].set_ylim(0, 66); ax[0].legend(loc='upper right')
lp = pd.read_csv('eda/output/08_lesion_presence.csv')
for i, (ds, lab) in enumerate([('DDR_train', 'DDR train (383)'), ('DDR_val', 'DDR val (149)'), ('DDR_test', 'DDR test (225)'), ('FGADR', 'FGADR (1,842)')]):
    r = lp[lp.ds_split == ds].iloc[0]; ax[1].bar(np.arange(4) + (i - 1.5) * 0.2, [r[f'{l}_%'] for l in LES], 0.17, color=C[i], label=lab)
ax[1].set(xticks=range(4), xticklabels=LES, ylabel='% of masked photos with lesion', ylim=(0, 128), yticks=range(0, 101, 20), title='(b) Lesion presence in the masked sets')
ax[1].legend(loc='upper center', ncol=2)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_data.pdf'); plt.close()

# ---------- 2. preprocessing example (IDRiD raw photo, never trained on) ----------
st = 'IDRiD_55'; SG = 'data/IDRiD/A. Segmentation'
raw = cv2.imread(f'{SG}/1. Original Images/b. Testing Set/{st}.jpg')
img, fov, geom = DP.preprocess_image(raw, 1024)
cl = DP.color_transform(np.ascontiguousarray(img[..., ::-1]), fov, 'clahe')
ov = img[..., ::-1].copy()
LESC = {'MA': '#257de0', 'HE': '#00b894', 'EX': '#f2a600', 'SE': '#ee7fac'}
for les, d in zip(LES, ['1. Microaneurysms', '2. Haemorrhages', '3. Hard Exudates', '4. Soft Exudates']):
    p = f'{SG}/2. All Segmentation Groundtruths/b. Testing Set/{d}/{st}_{les}.tif'
    if os.path.exists(p):
        m = DP.preprocess_mask(cv2.imread(p, cv2.IMREAD_GRAYSCALE), geom, 1024) > 0
        m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        ov[m] = np.array([int(LESC[les][i:i + 2], 16) for i in (1, 3, 5)])
fig, ax = plt.subplots(1, 4, figsize=(COL2, 1.95))
for a, im, t in zip(ax, [raw[..., ::-1], img[..., ::-1], cl, ov], ['(a) raw photo 4288×2848', '(b) FOV crop, 1024 px', '(c) CLAHE (L channel)', '(d) lesion masks']):
    a.imshow(im); a.set_title(t); a.axis('off')
for les, c in LESC.items(): ax[3].plot([], [], 's', color=c, label=les, ms=5)
ax[3].legend(loc='lower center', bbox_to_anchor=(0.5, -0.2), ncol=4, handletextpad=0.1, columnspacing=0.6)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_preprocess.png', dpi=220); plt.close()

# ---------- 3. architecture diagram ----------
fig, ax = plt.subplots(figsize=(COL2, 2.35)); ax.set_xlim(0, 100); ax.set_ylim(0, 34); ax.axis('off'); ax.grid(False)
def box(x, y, w, h, title, body, fc='#f5f7fb', ec=C[0], ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=1.2', fc=fc, ec=ec, lw=1.0, ls=ls))
    ax.text(x + w / 2, y + h - 1.6, title, ha='center', va='top', weight='bold', fontsize=7.5)
    ax.text(x + w / 2, y + h - 4.6, body, ha='center', va='top', fontsize=6.6, color=INK2, linespacing=1.25)
def arr(x0, y0, x1, y1, ls='-', c=INK2): ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='-|>', color=c, lw=0.9, ls=ls, shrinkA=0, shrinkB=0))
box(-1, 9, 20, 19, 'Input', 'fundus photo\nFOV crop, 1024 px\nCLAHE + ImageNet\nnormalisation\ngrading: full image\nseg.: 512×512 crops')
box(22, 9, 17, 19, 'Shared encoder', 'EfficientNet-B3\n(ImageNet init.)\n5 feature stages\nconv head\n1536 channels')
box(44, 20, 21, 12, 'Grading head', 'GAP ⊕ GMP (3072)\ndropout 0.3\nlinear → 5 logits')
box(44, 1, 21, 13, 'U-Net decoder', 'skips from stages 1–4\n4 sigmoid lesion maps\n(MA, HE, EX, SE)')
box(70, 20, 30, 12, 'Output A: DR grade 0–4', 'val-tuned rule: QWK cut-points\nor macro-F1 class weights', ec=C[1])
box(70, 1, 30, 13, 'Output B: lesion maps', 'pooled AP inside FOV\nval-tuned Dice thresholds', ec=C[1])
arr(19.6, 18.5, 21.4, 18.5); arr(39.6, 23, 43.4, 26); arr(39.6, 13, 43.4, 8); arr(65.6, 26, 69.4, 26); arr(65.6, 8, 69.4, 8)
arr(54.5, 14.6, 54.5, 19.4, ls='--', c=C[2])
ax.text(55.5, 17.0, 'M3: 16 lesion statistics\n(stop-gradient)', fontsize=6.3, color=INK, va='center')
ax.text(0, 3.5, 'Loss  M1: $L_g + \\lambda L_s$ ($\\lambda$ tuned on val.)\n         M2, M3: $\\sum_{t} (e^{-s_t}L_t + \\frac{1}{2}s_t)$, $s_t$ learned', fontsize=6.8, va='center')
plt.savefig(f'{OUT}/fig_arch.pdf'); plt.close()

# ---------- 4. validation curves ----------
logs = {m: [pd.read_csv(f'{r}/train_log.csv') for r in rs] for m, rs in RUNS.items()}
fig, ax = plt.subplots(1, 3, figsize=(COL2, 1.85))
for i, (m, L) in enumerate(logs.items()):
    for k, col in enumerate(['val_qwk_tuned', 'val_map']):
        n = min(len(l) for l in L); A = np.stack([l[col].to_numpy()[:n] for l in L]); ep = np.arange(1, n + 1)
        ax[k].fill_between(ep, A.min(0), A.max(0), color=C[i + 1], alpha=0.18, lw=0); ax[k].plot(ep, A.mean(0), color=C[i + 1], lw=1.6, label=m)
    if 'eff_lambda' in L[0]:
        n = min(len(l) for l in L); A = np.stack([l['eff_lambda'].to_numpy()[:n] for l in L])
        ax[2].plot(np.arange(1, n + 1), A.mean(0), color=C[i + 1], lw=1.6, label=f'{m} (end {A[:, -1].mean():.2f})')
        NUM[f'eff_lambda_end_{m}'] = A[:, -1].tolist()
ax[2].axhline(1.0, color=C[1], lw=1.2, ls='--', label='M1 fixed λ = 1.0')
for a in ax: a.axvspan(0.5, 2.5, color='#f0f0f0', lw=0, zorder=0); a.set_xlabel('epoch'); a.set_xticks([1, 4, 7, 10, 13])
ax[0].set(title='(a) Val. QWK (tuned cut-points)', ylim=(0.72, 0.95)); ax[1].set(title='(b) Val. mean AP (149 photos)')
ax[2].set(title='(c) Effective λ = $w_{seg}/w_{grade}$'); ax[0].legend(loc='lower right'); ax[2].legend(loc='lower left')
ax[0].text(1.5, 0.73, 'frozen\nencoder', ha='center', va='bottom', fontsize=6, color=INK2)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_curves.pdf'); plt.close()

# ---------- 5. segmentation AP per lesion ----------
def seg_ap(pos, neg):
    pos, neg = pos.sum(0), neg.sum(0); out = []
    for c in range(4):
        Pc = np.cumsum(pos[c][::-1]); Nc = np.cumsum(neg[c][::-1]); prec = Pc / np.maximum(Pc + Nc, 1); rec = Pc / Pc[-1]
        out.append(float((np.diff(rec, prepend=0) * prec).sum()))
    return out
ps = pd.read_csv('B2/runs/eval_test/per_seed.csv'); b2f = ps[(ps.model == 'B2F') & (ps.split == 'test')]
SEG = {'B2F': [b2f[f'AP_{l}'].to_numpy() for l in LES]}
for m, rs in RUNS.items():
    per = np.array([seg_ap(*(np.load(f'{r}/seghist_test_none.npz')[k] for k in ('pos', 'neg'))) for r in rs])   # [seed, lesion]
    SEG[m] = [per[:, c] for c in range(4)]
NUM['seg_ap_test_per_seed_noTTA'] = {m: {l: [float(v.mean()), float(v.std())] for l, v in zip(LES, a)} for m, a in SEG.items()}
fig, ax = plt.subplots(figsize=(COL1, 1.95))
for i, (m, a) in enumerate(SEG.items()):
    mu = np.array([v.mean() for v in a]); sd = np.array([v.std() for v in a]); xs = np.arange(5) + (i - 1.5) * 0.2
    mu5 = np.append(mu, mu.mean()); sd5 = np.append(sd, np.std([np.mean([v[s] for v in a]) for s in range(3)]))
    ax.bar(xs, mu5, 0.17, color=C[i], label=m, yerr=sd5, error_kw=dict(lw=0.7, capsize=1.5, ecolor=INK2))
ax.set(xticks=range(5), xticklabels=LES + ['Mean'], ylabel='Test AP (225 photos)', ylim=(0, 0.75))
ax.legend(ncol=4, loc='upper left'); plt.tight_layout(); plt.savefig(f'{OUT}/fig_seg_ap.pdf'); plt.close()

# ---------- 6. confusion matrices: B1 (same 3,751 photos), M2 final DDR, M2 final IDRiD ----------
E = np.load(f'{M2}/ensemble_preds.npz', allow_pickle=True)
kv, kt = [str(k) for k in E['keys_val']], [str(k) for k in E['keys_test']]
def b1(split, keys):
    Ps = []
    for s in (42, 43, 44):
        z = np.load(f'{B1R}/ce_s{s}/preds_{split}_flip4.npz', allow_pickle=True); idx = {str(k)[1:]: i for i, k in enumerate(z['keys'])}
        Ps.append(z['rep'][[idx[k] for k in keys]].astype(np.float64)); y = z['y'][[idx[k] for k in keys]]
    return np.mean(Ps, 0), y
Pv1, yv1 = b1('val', kv); Pt1, yt1 = b1('test', kt); assert (yt1 == E['y_test']).all()
b1_f1 = DR.apply_class_weights(Pt1, DR.tune_class_weights_f1(Pv1, yv1)); b1_q = DR.apply_cutpoints(Pt1, DR.tune_cutpoints_qwk(Pv1, yv1))
NUM['B1_same_photos'] = dict(qwk_rule=[DR.qwk(yt1, b1_q), DR.macro_f1(yt1, b1_q)], f1_rule=[DR.qwk(yt1, b1_f1), DR.macro_f1(yt1, b1_f1)])
FS = json.load(open('Final/results_M2/M2_final_summary.json'))
from sklearn.metrics import confusion_matrix
cms = [('B1, DDR test', confusion_matrix(yt1, b1_f1, labels=range(5)), DR.qwk(yt1, b1_f1), DR.macro_f1(yt1, b1_f1)),
       ('M2 final, DDR test', np.array(FS['ddr_test']['grading']['macro-F1 class weights']['cm']), FS['ddr_test']['grading']['macro-F1 class weights']['qwk'], FS['ddr_test']['grading']['macro-F1 class weights']['macro_f1']),
       ('M2 final, IDRiD test', np.array(FS['idrid_test']['grading']['macro-F1 class weights']['cm']), FS['idrid_test']['grading']['macro-F1 class weights']['qwk'], FS['idrid_test']['grading']['macro-F1 class weights']['macro_f1'])]
fig, ax = plt.subplots(1, 3, figsize=(COL2, 2.45))
for a, (t, cm, q, f) in zip(ax, cms):
    rn = cm / np.maximum(cm.sum(1, keepdims=True), 1); a.imshow(rn, cmap='Blues', vmin=0, vmax=1); a.grid(False)
    for i in range(5):
        for j in range(5): a.text(j, i, f'{cm[i, j]}\n{100 * rn[i, j]:.0f}%', ha='center', va='center', fontsize=5.6, color='white' if rn[i, j] > 0.55 else INK)
    a.set(xticks=range(5), yticks=range(5), xlabel='predicted grade', ylabel='true grade', title=f'{t}\nQWK {q:.3f} | macro F1 {f:.3f}')
    for s in a.spines.values(): s.set_visible(False)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_confusion.pdf'); plt.close()

# ---------- 7. IDRiD domain shift: expected grade per true grade ----------
ip = pd.read_csv('Final/results_M2/idrid_grading_predictions.csv'); Pi = ip[[f'p{k}' for k in range(5)]].to_numpy(); yi = ip.grade.to_numpy()
Pd, yd = E['P_test'].astype(np.float64), E['y_test']
fig, ax = plt.subplots(figsize=(COL1, 1.95))
for i, (lab, P, y) in enumerate([('DDR test (n=3,751)', Pd, yd), ('IDRiD test (n=103)', Pi, yi)]):
    eg = P @ np.arange(5); data = [eg[y == k] for k in range(5)]; pos = np.arange(5) + (i - 0.5) * 0.36
    bp = ax.boxplot(data, positions=pos, widths=0.3, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=1), whiskerprops=dict(color=INK2, lw=0.7), capprops=dict(color=INK2, lw=0.7))
    for b in bp['boxes']: b.set(facecolor=C[i], edgecolor='white', alpha=0.85)
    ax.plot([], [], 's', color=C[i], label=lab); NUM[f'expected_grade_mean_{lab[:5].strip()}'] = [float(d.mean()) for d in data]
ax.plot([-0.4, 4.4], [-0.4, 4.4], color=INK2, lw=0.7, ls=':', label='ideal')
ax.set(xticks=range(5), xticklabels=[str(k) for k in range(5)], xlim=(-0.6, 4.6), xlabel='true grade', ylabel='expected grade $\\sum_k k\\,p_k$', ylim=(-0.2, 4.2)); ax.legend(loc='lower right')
plt.tight_layout(); plt.savefig(f'{OUT}/fig_idrid_shift.pdf'); plt.close()

json.dump(NUM, open(f'{OUT}/numbers.json', 'w'), indent=1, default=float)
print(json.dumps(NUM, indent=1, default=float)[:3000])
