"""Confusion matrices of B1's FINAL model (3-seed ensemble + chosen TTA) on the DDR test set, for both
decision rules. Nothing is trained or re-tuned on test: it reads the saved predictions, the QWK cut-points
from final_tta_ensemble.json and the macro-F1 class weights from macroF1_class_weights.json (both chosen
on validation). Run from B1/:  python src/confusion_final.py
"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, cohen_kappa_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
from decision_rules import apply_cutpoints, apply_class_weights

EXP = Path(glob.glob("DR_B1_out/experiments/DDR+FGADR_weights0.5_1024px*/")[0])
fin = json.load(open(EXP / "results" / "final_tta_ensemble.json"))
w = np.asarray(json.load(open(EXP / "results" / "macroF1_class_weights.json"))["log_weights"])
zs = [np.load(EXP / "runs" / f"ce_s{s}" / f"preds_test_{fin['tta']}.npz", allow_pickle=True) for s in (42, 43, 44)]
assert all((z["keys"] == zs[0]["keys"]).all() for z in zs)
P, y = np.mean([z["rep"] for z in zs], 0).astype(np.float64), zs[0]["y"].astype(int)

rules = {"QWK cut-points": apply_cutpoints(P, fin["thresholds"]),
         "macro-F1 class weights": apply_class_weights(P, w)}
names = ["0 none", "1 mild", "2 moderate", "3 severe", "4 PDR"]
fig, ax = plt.subplots(2, 2, figsize=(13, 11))
out = {}
for r, (rule, pred) in enumerate(rules.items()):
    cm = confusion_matrix(y, pred, labels=range(5)); rn = cm / cm.sum(1, keepdims=True)
    qwk, mf1 = cohen_kappa_score(y, pred, weights="quadratic"), f1_score(y, pred, average="macro")
    out[rule] = dict(qwk=qwk, macro_f1=mf1, acc=float((y == pred).mean()), cm=cm.tolist())
    pd.DataFrame(cm, index=[f"true {n}" for n in names], columns=[f"pred {n}" for n in names]).to_csv(
        EXP / "results" / f"confusion_final_{rule.split()[0].replace('-', '')}.csv")
    for c, (M, fmt, t) in enumerate([(cm, "d", "counts"), (rn, ".2f", "row-normalised (diagonal = recall)")]):
        a = ax[r, c]; a.imshow(rn, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                a.text(j, i, format(M[i, j], fmt), ha="center", va="center", color="white" if rn[i, j] > 0.5 else "black")
        a.set_xticks(range(5), names, rotation=30); a.set_yticks(range(5), names)
        a.set_xlabel("predicted"); a.set_ylabel("true")
        a.set_title(f"{rule}: {t}\nQWK {qwk:.3f} | macro F1 {mf1:.3f}", fontsize=10)
fig.suptitle(f"B1 final model on DDR test (n={len(y)}): 3-seed ensemble, TTA {fin['tta']}; rules chosen on validation")
plt.tight_layout()
for p in (EXP / "results" / "B1_confusion_final.png", Path("figures/B1_confusion_final.png")):
    plt.savefig(p, dpi=130)
json.dump(out, open(EXP / "results" / "confusion_final.json", "w"), indent=1, default=float)
for k, v in out.items(): print(f"{k}: QWK {v['qwk']:.4f}  macroF1 {v['macro_f1']:.4f}  acc {v['acc']:.4f}")
