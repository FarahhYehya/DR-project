# B2 / B2F on the DDR segmentation test set (225 photos)

Scored from the saved probability maps (`pred_test`, `pred_test_tta`) with the same AP definition as training
(`seg_b2.APMeter`: pixel AP per lesion, all test photos pooled, inside the FOV). Dice uses each run's
validation-chosen thresholds. Check: recomputing val AP from the saved val maps reproduces the AP recorded at
export for all 6 runs. Nothing was chosen on test. Script: `eval_seg.py` (copy in this folder).

## Controlled comparison (per seed, no TTA; mean of seeds 0/1/2)

| | MA | HE | EX | SE | Mean AP | Mean Dice |
|---|---|---|---|---|---|---|
| B2 (DDR only) | 0.167 | 0.385 | 0.595 | 0.391 | 0.384 ± 0.015 | 0.470 |
| B2F (+FGADR) | 0.157 | 0.482 | 0.605 | 0.385 | 0.407 ± 0.004 | 0.455 |

## Final row (3-seed average of flip-TTA maps)

| | MA | HE | EX | SE | Mean AP |
|---|---|---|---|---|---|
| B2 | 0.181 | 0.472 | 0.621 | 0.490 | 0.441 |
| B2F | 0.167 | 0.525 | 0.625 | 0.442 | 0.440 |

## Why test is much lower than validation (0.60)

Not an evaluation bug (masks present for all photos, predictions aligned, val reproduced exactly). The DDR
segmentation test split differs from val: MA present in 55% of test photos vs 89% of val, SE 19% vs 58%;
HE area per photo is 3x val; several test masks are drawn as large coarse regions (see
`../../figures/b2f_test_examples.jpg`), which pixel AP counts as missed area.

## Published results on the same DDR test set (pixel AUC-PR = our AP)

From RTNet (Huang et al., arXiv 2201.11037, Table II; trained on DDR, tested on the 225 DDR test photos):

| Method | EX | HE | MA | SE | Mean |
|---|---|---|---|---|---|
| U-Net (reported there) | 0.551 | 0.390 | 0.033 | 0.246 | 0.305 |
| L-Seg | 0.565 | 0.359 | 0.117 | 0.265 | 0.327 |
| RTNet | 0.567 | 0.366 | 0.118 | 0.294 | 0.336 |
| **Ours B2 (per seed, no TTA)** | 0.595 | 0.385 | 0.167 | 0.391 | 0.384 |
| **Ours B2F (per seed, no TTA)** | 0.605 | 0.482 | 0.157 | 0.385 | 0.407 |

Training resolution and AP implementation can differ between papers, so treat this as a reference point,
not a controlled comparison. Same paper, Table VII (trained on DDR, tested on IDRiD): RTNet EX 0.680,
HE 0.450, MA 0.211, SE 0.340 (mean 0.420); U-Net mean 0.393 - a reference for our IDRiD check.
