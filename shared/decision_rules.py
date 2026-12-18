"""B1 decision rules, to apply unchanged to M1-M4 grading outputs.

Input: P = (n, 5) softmax probabilities of the grading head (CE), averaged over seeds/TTA if you ensemble.
Both rules are tuned on the model's OWN validation predictions, then applied once to test.
"""
import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score

def qwk(y, p):
    return cohen_kappa_score(y, p, weights="quadratic")

def macro_f1(y, p):
    return f1_score(y, p, labels=range(5), average="macro", zero_division=0)

# ---- Rule 1: cut-points on the expected grade, tuned for QWK (B1's reported FINAL rule) ----
def apply_cutpoints(P, th):
    return np.searchsorted(np.sort(th), P @ np.arange(5), side="right")

def tune_cutpoints_qwk(Pv, yv, init=(0.5, 1.5, 2.5, 3.5), rounds=3, gap=0.02, n_cand=80):
    """Same coordinate ascent as B1's tune_thresholds (validation only)."""
    s = Pv @ np.arange(5); th = list(init)
    lo_g, hi_g = min(s.min(), init[0]) - 0.5, max(s.max(), init[-1]) + 0.5
    for _ in range(rounds):
        for i in range(4):
            lo = th[i - 1] + gap if i > 0 else lo_g
            hi = th[i + 1] - gap if i < 3 else hi_g
            if not lo < hi:
                continue
            c = np.unique(np.r_[np.linspace(lo, hi, n_cand), th[i]])
            th[i] = float(c[np.argmax([qwk(yv, np.searchsorted(th[:i] + [v] + th[i + 1:], s, side="right")) for v in c])])
    return th

# ---- Rule 2: class weights on the probabilities, tuned for macro F1 (B1 section 14) ----
def apply_class_weights(P, log_w):
    return (np.log(P + 1e-9) + np.asarray(log_w)).argmax(1)        # argmax of P_c * exp(w_c)

def tune_class_weights_f1(Pv, yv, rounds=4, grid=np.linspace(-2.5, 2.5, 101)):
    w = np.zeros(5)                                                 # grade 0 fixed at weight 1
    for _ in range(rounds):
        for c in range(1, 5):
            w[c] = grid[np.argmax([macro_f1(yv, apply_class_weights(Pv, np.r_[w[:c], v, w[c + 1:]])) for v in grid])]
    return w

if __name__ == "__main__":        # usage example
    # Pv, yv = validation probabilities / labels ; Pt, yt = test
    # th = tune_cutpoints_qwk(Pv, yv);   pred_qwk = apply_cutpoints(Pt, th)
    # w  = tune_class_weights_f1(Pv, yv); pred_f1 = apply_class_weights(Pt, w)
    pass
