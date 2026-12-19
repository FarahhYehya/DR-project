"""Qualitative figure: M2 final (3 seeds + flip4) lesion maps on DDR test and IDRiD photos (GPU, ~1 min).
Thresholds are the Dice thresholds chosen on DDR validation (Final/results_M2/choices_from_ddr_val.json)."""
import os, sys, json, numpy as np, cv2, torch, torch.nn.functional as F
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = '/mnt/d/Kolya/Tasks/DR-project'; os.chdir(ROOT); sys.path[:0] = ['B2', 'report/src']
import ddr_preprocess as DP; from _m2net import M2Net
M2 = 'M2/runs/M2_fb57dfed02'; CH = json.load(open('Final/results_M2/choices_from_ddr_val.json')); THR = np.array(CH['seg_thresholds']) / 255
DEV = 'cuda'; MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)
models = []
for s in (42, 43, 44):
    m = M2Net(); m.load_state_dict(torch.load(f'{M2}/uw_s{s}/best.pt', map_location='cpu', weights_only=True)['ema']); models.append(m.to(DEV).eval())
# two DDR test photos with the most annotated lesion types and pixels (chosen by ground truth only, not by prediction quality)
h = np.load(f'{M2}/uw_s42/seghist_test_none.npz'); pos = h['pos'].sum(-1)            # [N, 4] lesion pixels
score = (pos > 0).sum(1) * 1e9 + pos[:, 0] * 50 + pos.sum(1); order = np.argsort(-score)
keys = [str(h['keys'][order[0]]), str(h['keys'][order[3]])]
cases = [('DDR test', os.path.expanduser('~/b2_cache/s1024'), k) for k in keys] + [('IDRiD test', os.path.expanduser('~/idrid_cache/s1024'), 'is_IDRiD_63')]
COL = np.array([[0x25, 0x7d, 0xe0], [0x00, 0xb8, 0x94], [0xf2, 0xa6, 0x00], [0xee, 0x7f, 0xac]], np.uint8)
def paint(img, masks):
    o = img.copy()
    for c in (2, 1, 3, 0): o[cv2.dilate(masks[c].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = COL[c]
    return o
fig, ax = plt.subplots(3, 3, figsize=(7.1, 7.3))
for r, (name, cache, k) in enumerate(cases):
    bgr = cv2.imread(f'{cache}/{k}.jpg'); pk = cv2.imread(f'{cache}/{k}_mask.png', cv2.IMREAD_UNCHANGED)
    fov = ((pk >> 7) & 1).astype(np.uint8); gt = np.stack([(pk >> c) & 1 for c in range(4)]).astype(bool)
    rgb = np.ascontiguousarray(bgr[..., ::-1]); cl = DP.color_transform(rgb, fov, 'clahe')
    x = torch.from_numpy(cl).to(DEV).permute(2, 0, 1)[None].float(); x = ((x / 255 - MEAN) / STD) * torch.from_numpy(fov).to(DEV).float()
    p = 0
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for v in [(), (3,), (2,), (2, 3)]:
            for m in models:
                o = torch.sigmoid(m(x.flip(v) if v else x, grade=False)['s'].float()); p = p + (o.flip(v) if v else o)
    p = (p / 12)[0].cpu().numpy() * fov
    pred = p >= THR[:, None, None]
    for c_, (im, t) in enumerate([(rgb, f'{name}: photo'), (paint(rgb, gt), 'ground truth'), (paint(rgb, pred), 'M2 final prediction')]):
        ax[r, c_].imshow(im); ax[r, c_].set_title(t, fontsize=8.5, family='serif'); ax[r, c_].axis('off')
    print(name, k, 'gt px', gt.sum((1, 2)).tolist(), 'pred px', pred.sum((1, 2)).tolist())
for c, l in enumerate(['MA', 'HE', 'EX', 'SE']): ax[2, 1].plot([], [], 's', color=COL[c] / 255, label=l, ms=6)
fig.legend(*ax[2, 1].get_legend_handles_labels(), loc='lower center', ncol=4, frameon=False, prop=dict(family='serif', size=8))
plt.tight_layout(rect=(0, 0.03, 1, 1)); plt.savefig('report/figures/fig_qualitative.jpg', dpi=200, pil_kwargs=dict(quality=88)); print('ok')
