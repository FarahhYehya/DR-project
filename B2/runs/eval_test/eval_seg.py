"""Score B2 / B2F saved probability maps on DDR test (and val, as a check). Same AP/Dice definition as seg_b2.APMeter.
Controlled comparison: per seed, plain maps, Dice at the run's own val thresholds.
Final row: 3-seed average of the TTA maps; Dice thresholds chosen on the val final maps."""
import sys, json, numpy as np, pandas as pd, torch
sys.path.insert(0, "/mnt/d/Kolya/Tasks/DR-project/B2")
import seg_b2 as S, ddr_preprocess as P
R = "/mnt/d/Kolya/Tasks/DR-project/B2/runs"; OUT = f"{R}/eval_test"; import os; os.makedirs(OUT, exist_ok=True)
L = S.LESIONS
cfg = S.make_cfg(json.loads(os.environ["B2_NB_OVERRIDES"]))
pools = S.make_pools(S.load_meta(cfg))
GT = {}
def gt(row):
    k = row["key"]
    if k not in GT:
        _, les, fov = S.read_cached(row); GT[k] = (torch.from_numpy(les[None].astype(np.float32)), torch.from_numpy(fov[None, None].astype(np.float32)))
    return GT[k]
def score(split, load):          # load(key) -> uint8 [4,H,W]
    m = S.APMeter()
    for row in pools[split].to_dict("records"):
        t, f = gt(row); q = torch.from_numpy(load(row["key"])[None])
        m.update(q, t, torch.ones(1, 4, dtype=torch.bool), f)
    return m
def dice_at(m, thr):            # Dice per lesion at fixed thresholds (from val)
    out = {}
    for c, l in enumerate(L):
        tp, fp, P_ = m._curves(c); k = 255 - thr[l]["threshold_q"]
        out[l] = float(2 * tp[k] / max(tp[k] + fp[k] + P_, 1))
    return out
rows = []
for v in ("B2", "B2F"):
    for s in (0, 1, 2):
        rd = f"{R}/{v}_s{s}_nogit"; thr = json.load(open(f"{rd}/thresholds_val.json"))["thresholds"]
        for split in ("val", "test"):
            m = score(split, lambda k: np.load(f"{rd}/pred_{split}/{k}.npz")["prob"])
            ap, d = m.ap(), dice_at(m, thr)
            rows.append(dict(model=v, seed=s, split=split, **{f"AP_{l}": ap[l] for l in L}, AP_mean=ap["mean"],
                             **{f"Dice_{l}": d[l] for l in L}, Dice_mean=float(np.mean([d[l] for l in L]))))
            print(v, s, split, "AP", round(ap["mean"], 4), "Dice", round(rows[-1]["Dice_mean"], 4), flush=True)
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/per_seed.csv", index=False)
# check: val AP from these maps must equal the AP recorded at export
for v in ("B2", "B2F"):
    for s in (0, 1, 2):
        rec = json.load(open(f"{R}/{v}_s{s}_nogit/thresholds_val.json"))["val_AP_plain"]["mean"]
        got = df[(df.model == v) & (df.seed == s) & (df.split == "val")].AP_mean.item()
        assert abs(rec - got) < 1e-6, (v, s, rec, got)
print("check passed: val AP recomputed from the saved maps = AP recorded at export")
# Final row: 3-seed ensemble of TTA maps, thresholds from val ensemble
final = {}
for v in ("B2", "B2F"):
    ens = lambda split: (lambda k: np.round(np.mean([np.load(f"{R}/{v}_s{s}_nogit/pred_{split}_tta/{k}.npz")["prob"].astype(np.float32) for s in (0, 1, 2)], 0)).astype(np.uint8))
    mv = score("val", ens("val")); thr = mv.best_dice(); mt = score("test", ens("test"))
    final[v] = dict(val_AP=mv.ap(), test_AP=mt.ap(), test_Dice=dice_at(mt, thr), thresholds_from_val=thr)
    print(v, "FINAL test AP", round(final[v]["test_AP"]["mean"], 4), {l: round(final[v]["test_AP"][l], 3) for l in L})
json.dump(dict(definition="pixel AP per lesion, all test images pooled, inside FOV (seg_b2.APMeter); Dice at val-chosen thresholds",
               final_row=final), open(f"{OUT}/final_row.json", "w"), indent=1, default=float)
