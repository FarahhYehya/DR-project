# B1_grading_baseline_fixed.ipynb: change log, run guide, test report

Input: `B1_grading_baseline (1).ipynb` (the teammate's latest version, with the `np.clip` change in `apply_thresholds`).
Output: `B1_grading_baseline_fixed.ipynb`. Same architecture (EfficientNet-B3, GAP+GMP head, EMA, AdamW, cosine schedule, AMP), same task (grades 0–4), same DDR val/test definition, same Stage A / Stage B design.

**The full real-data run has been completed** (laptop, RTX 5070 Ti, WSL, 1024 px, about 7 hours). Results are in section 5.

---

## 1. What caused the QWK crash

`ValueError: 'list' argument must have no negative elements` in `qwk()` for the regression head.

- It was **not** the threshold search. With 4 sorted thresholds, `np.digitize` always returns 0–4, so the teammate's `np.clip` around it changes nothing.
- The negative numbers came from **NaN model outputs**. In `decode()` the regression branch does `np.clip(np.rint(rep), 0, 4).astype(int)`. NaN survives `clip`, and `NaN.astype(int)` gives −9223372036854775808. That is the negative index `bincount` complained about.
- So the regression model's output became NaN during epoch 1, most likely from float16 overflow in the head under mixed precision. The old `fit()` had no check, so nothing stopped it until QWK.

**The fix has three parts:**
- The head now runs in float32.
- Training stops at the first non-finite output, loss or gradient, and reports which batch it was.
- `decode` and `qwk` refuse NaN or out-of-range values with a clear message instead of a NumPy error.

## 2. Changes by section

| Section (new notebook) | Change | Why (brief item) |
|---|---|---|
| 0.1 Config | New: `TRAIN_SOURCES` (cohort), `RUN_STAGE_A` / `FORCE_LOSS`, `RUN_MODE` (`resume`/`reset`), `REBUILD_CACHE`, `PREPROC_VERSION`, `AUG` dict, `PROFILE="fallback768"`, `TTA_CANDIDATES`, `MAX_SKIPPED_STEPS`. `CACHE_SOURCES` always both datasets. | B3, C1, C2, E, I |
| 1 Preprocessing | `find_fov` returns a `fallback` flag. `process_one` records SHA-256, FOV box, FOV fraction, raw/processed size and read errors (never crashes on a corrupt file). Cache version bumped to `geom-v2`. Geometry (crop, resize, pad, JPEG 95) unchanged. | B2, D1, C1 |
| 2.1 Metrics | Validated `qwk` (checks for empty, NaN, non-integer and out-of-range values; uses `np.add.at`), `apply_thresholds` (exactly 4 finite thresholds, `searchsorted`), `tune_thresholds` (score-aware bounds, including negative values; strictly ordered with a minimum gap; validation only). `decode` refuses NaN. | A1, A2 |
| 2.2 Splits | Duplicate edges now follow the **team EDA's rule** (team decision): a pair is a *candidate* when pHash ≤ 8 **and** dHash ≤ 10 (on the FOV-cropped photo) and is linked only when the vessel-pattern (high-pass) thumbnails also correlate ≥ 0.90; identical SHA-256 and the same stem within a dataset always link. Hashes/thumbnails are computed once from the cache (`dup_features_*.npz`); every candidate with its correlation and verdict is saved to `duplicate_candidates.csv`, and the closest confirmed cross-split pairs and the strongest rejected candidates are plotted for inspection. Old rule: pHash ≤ 4 alone, which chained look-alike fundi into one giant group. Val photos are now dropped if their group holds a **grading or segmentation** test photo (before: grading test only). **Master split** independent of the cohort; `cohort_split` only removes FGADR train rows. `check_split_integrity` asserts grades 0–4, no seg-only/ungradable rows, non-empty splits, all 5 train classes, no FGADR in val/test, and no group overlaps. | A3, B1–B4 |
| 2.3 Cache signature | `cache_signature.json` (version, size, FOV erosion, interpolation, JPEG quality, sources, keys + checksum, source fingerprint). If anything is missing or different, the notebook stops and says what. | C1 |
| 2.4 Experiment identity | Config hash covering cohort, imbalance, weight power, backbone, resolution, batch/accum, optimiser settings, colour mode, augmentation, preprocessing version, split hash and head version. Folder `experiments/<id>_<hash>/`. A `config.json`, `last.pt`, `best.pt`, `result.json` or prediction file with another hash is refused. `RUN_MODE="reset"` archives the old folder. | C2, H3, H10 |
| 2.5 Imbalance | `compute_class_weights` (fails on an absent class; mean sample weight = 1), `make_sampler` (seeded generator), `expected_sampling`. Weights and sampler are never combined. | F1, F2 |
| 2.6 Augmentation | Rotation **±10°** (was 0–360°), horizontal flip 50%, zoom 0.95–1.05, shift ±3%, brightness/contrast/gamma 0.9–1.1. No vertical flips. Val/test untouched. | E |
| 2.7 Model | Head in float32. **CORAL**: cut-points = `t0 + cumsum(softplus(d))`, logits = `score − t_k`, always ordered. The CE head is unchanged. Regression is unchanged except fp32. | G2, A1 |
| 2.8 Training epoch | Steps = `ceil(batches / ACCUM)`; the last partial window is stepped and scaled by its real size; finite checks on outputs, loss, gradients, parameters and BN buffers; logs the sampled class share per epoch. | G3, H1, F2 |
| 2.9 Self-tests | 14 tests (section J of the brief), run on every execution on synthetic data. | J |
| 3 Data loading | FGADR: prints all raw severity strings and **stops** on unknown ones (was: silently dropped). DDR: stops if labelled photos are missing. Unreadable photos are listed in `unreadable_photos.csv`. | L, D1 |
| 4 Splits | Saves `master_splits_<hash>.csv` and `cohort_DDR_*.csv` / `cohort_DDR+FGADR_*.csv`, asserts identical DDR val/test keys, prints final counts by (dataset, split, grade) from the final tables, prints class weights and sampling shares. | B3, F2, H2 |
| 5 QA (new) | FOV fallback rates per dataset + montage of every fallback; FOV/size histograms; colour statistics inside the retina (RGB, LAB, HSV, luminance percentiles, dark/bright fraction, sharpness) for raw → geometry → colour stages; DDR-vs-FGADR standardised mean differences; boxplots; montage by dataset × grade; optional grade-matched domain classifier (with the caveat); augmentation montage. | D, E |
| 6 Training | Optimiser steps from `ceil`; RNG states (Python, NumPy, Torch, CUDA, sampler) saved in `last.pt`; config hash checked on resume/reuse; thresholds stored in `best.pt` and `result.json`. | C2, G3, H5 |
| 7–8 Stage A/B | Stage A optional (`RUN_STAGE_A=False` + `FORCE_LOSS` for the data-source / imbalance experiments). The plot says the training loss is not comparable across losses. | G1, H8, I |
| 9 Test | Natural + validation-tuned results: QWK + bootstrap CI, macro-F1, accuracy, MAE, per-class recall, confusion matrix, referable sens/spec/AUC; 3 seeds mean ± std. Thresholds always from validation. | H4–H7 |
| 11 TTA | TTA recipe (none / hflip / 4 flips incl. vertical) **chosen on validation**, then applied once to test. Reported separately. | H9 |
| 12 Compare (new) | Paired bootstrap between two experiments; refuses if the test keys differ. | H7, B3 |

**Not changed, on purpose:**
- connected-component grouping and the conservative drop rules (a train photo goes if its group touches any val/test photo of either task);
- the loss formulas for CE and regression; the backbone and head architecture; the colour transform (CLAHE at load time);
- IDRiD is not used for training;
- the optional focal, LDAM, label-smoothing and cRT experiments (F3) are **not** implemented, as the brief says.

**For the report:** the original pHash ≤ 4 rule built one group of about 2,982 photos and removed about 2.4k DDR + 607 FGADR training photos and about 1k val photos. With the EDA's confirmed rule only real duplicates are removed (see 4.3). It is still an image-level split; DDR has no patient IDs. Very washed-out/blank photos can be "confirmed" as duplicates of each other; they are almost all ungradable (grade 5) and never enter grading, so this is harmless.

## 3. Run guide

**Before anything:** an old cache (`cache_s1024.tar` from the old notebook) is refused, because it has no signature. The first run rebuilds the cache, which took about 45 minutes on a T4.

| Step | Settings | Purpose |
|---|---|---|
| 1. Smoke test | `DRY_RUN=True` (tiny subset, 256 px, 1 epoch) | checks the pipeline, checkpoint save/reload and self-tests. Numbers mean nothing |
| 2. Data check | `DRY_RUN=False`, run sections 0–5 only (stop before section 6) | read the counts, FOV failures, QA tables and montages; agree as a team they look OK |
| 3. Stage A | `TRAIN_SOURCES=["DDR","FGADR"]`, `IMBALANCE="weights"`, `RUN_STAGE_A=True` | winning loss on validation (`winner.json`) |
| 4. Exp 1 | `RUN_STAGE_A=False`, `FORCE_LOSS=<winner>`; once with `["DDR","FGADR"]`, once with `["DDR"]` | data-source comparison, 3 seeds each |
| 5. Exp 2 | same cohort, `IMBALANCE` = `"weights"`, `"sampler"`, `"none"` (one run each) | imbalance comparison |
| 6. Compare | set `COMPARE_WITH` in section 12 | paired bootstrap on identical test images |

- **Screening vs final:** `PROFILE="fast"` (512 px) is for debugging and screening. Final numbers need `PROFILE="full"` (1024). If 1024 does not fit, use `"fallback768"` for **every** model (B1, B2, M1–M3).
- **Colab:** upload the notebook, use a T4 or better runtime, add the FGADR folder as a Drive shortcut, and check `FGADR_DRIVE_DIR`. Results go to `MyDrive/DR_B1/experiments/<id>/`.
- **On the laptop (WSL):** nothing is downloaded. The notebook reads `LOCAL_FGADR_ROOT` (FGADR on `D:`) and `LOCAL_DDR_ROOT` (`~/dr-data/DDR`) from the config cell, keeps the image cache in `~/dr_cache` and writes results to `./DR_B1_out`. DDR must be **fully** downloaded first: the notebook stops if labelled photos are missing. Start Jupyter with `source ~/venvs/dr-project/bin/activate && jupyter lab`.
- **Disconnects:** run again with the same settings (`RUN_MODE="resume"`); each run continues from `last.pt`. To start one again from scratch: `RUN_MODE="reset"`.

### Bugs found by testing (fixed)

| Problem | Effect before the fix | Fix |
|---|---|---|
| Python 3.14 starts DataLoader workers with `forkserver`, which cannot see classes defined in a notebook | crash at the first training batch (Python 3.14 only; Colab's 3.12 was fine) | `multiprocessing_context="fork"` on Linux |
| Resuming put the saved random-number state on the GPU | **every resume after a disconnect crashed** (`RNG state must be a torch.ByteTensor`) | states moved to the CPU before restoring |
| **float16 overflow on a real 1024 px photo**: one DDR test image produced inf/NaN in the backbone under float16 mixed precision (the likely root of the original regression NaN) | the run stopped at the test predictions (caught by the new finite checks instead of giving silent garbage) | **bfloat16** on GPUs that support it (same speed class, float32 range, no loss scaling); on float16-only GPUs (Colab T4) a batch that overflows is recomputed in float32. New self-test 15 |
| Augmentation montage (section 5.5) read only the first batch | **crash with `PROFILE="full"`** (8 images per batch, 10 examples) | all batches are collected |
| Nothing checked that photo keys are unique | two photos with the same name would silently share one cached image | the notebook stops with a clear message if names collide |

Expected behaviour, not a bug: with mixed precision, the first ~5–7 optimiser steps of a run are skipped while the loss scaler calibrates (printed as "skipped steps"). In real runs (hundreds of steps per epoch) this is negligible; more than 50 skipped steps in one epoch stops training.

## 4. Test report

**Environment:** WSL2 Ubuntu, Python 3.14, PyTorch 2.16 (CUDA 13.2), **RTX 5070 Ti Laptop GPU**. The data was a **synthetic** fake dataset (`src/make_fake_data.py`: 40 FGADR + 120 DDR made-up fundus images in the real folder layout).
**All numbers from these runs are meaningless for the project.** They only show that the code works.

### 4.1 Self-tests (section J of the brief): 16/16 passed

| # | Test | Result |
|---|---|---|
| 1 | custom QWK = scikit-learn quadratic kappa | PASS |
| 2 | negative regression scores + negative thresholds → only grades 0–4 | PASS |
| 3 | label −1 / prediction 5 / NaN → clear error (not a bincount error) | PASS |
| 4 | threshold tuning on negative scores → 4 finite ordered thresholds | PASS |
| 5 | CE / regression / CORAL one-batch forward+backward: finite outputs, loss, gradients | PASS |
| 6 | CORAL cut-points ordered, P(y>k) non-increasing | PASS |
| 7 | 7 batches with ACCUM=3 → 3 optimiser steps (last partial window stepped) | PASS |
| 8 | class weights finite, positive, mean 1; absent class → error | PASS |
| 9 | sampler reproducible with the same seed; rare classes oversampled | PASS |
| 10 | leakage rules (train/val dropped for grading **and** segmentation held-out duplicates) | PASS |
| 11 | DDR-only and DDR+FGADR have identical val/test; FGADR only in training | PASS |
| 12 | stale / incomplete cache refused | PASS |
| 13 | augmentation: val/test deterministic, valid RGB, retina kept (>90%) | PASS |
| 14 | config mismatch cannot reuse a run; reset archives the old run | PASS |
| 15 | a batch that overflows float16 is recomputed in float32 instead of crashing | PASS |
| 16 | hash candidates are linked only when the vessel thumbnails confirm them; identical files always link | PASS |

### 4.2 Whole-notebook runs (all 33 code cells, on the GPU)

| Run | What it checked | Result |
|---|---|---|
| Dry run from scratch (`DRY_RUN=True`) | image preparation + signed cache, leakage, QA section, Stage A (3 losses), Stage B, test metrics, Grad-CAM, TTA chosen on validation | no errors, 3.5 min |
| Training run, 10 epochs × 3 losses | the models actually learn; **regression (the old crash) has no NaN** | skipped steps → 0 after the first epoch; fake-data val QWK rose from 0 to 0.73–0.85 (tuned) for all three losses |
| Same config again | finished runs reused, not retrained | PASS ("already finished (same config …)") |
| `TRAIN_SOURCES=["DDR"]` in the same output folder | new experiment folder; identical DDR val/test | PASS (separate `DDR_…` folder, check printed) |
| Cache signature says FGADR missing | refuse | PASS: "cache does not contain source(s) ['FGADR']" |
| Cache from the old notebook (no signature) | refuse | PASS: "no cache_signature.json …" |
| Run killed after 3 of 6 epochs, then started again | resume | PASS (after the RNG fix above): "resuming after epoch 3", continued at epoch 4 |

| `PROFILE="full"` (1024 px) with ImageNet-pretrained weights, 3 epochs | the real final setting | no errors (after the montage fix above); gradient checkpointing switched off automatically |

### 4.3 Checks on the real data (before DDR finished downloading)

| Check | Result |
|---|---|
| DDR label files (`train.txt`, `test.txt`) | 10,940 lines, all `name grade`, grades 0–5 only, no photo listed twice |
| 100 real photos (60 DDR, 40 FGADR) through the preprocessing | 0 unreadable, 0 FOV fallbacks, crops look correct; ~0.1 s and ≤250 MB RAM per photo (DDR photos up to 5184×3456) → image-preparation workers capped at 16 |
| GPU memory, RTX 5070 Ti 12 GB (random images) | 1024 px batch 4: 7.5 GB without / 2.0 GB with gradient checkpointing (29 vs 52 ms per image); 768 px: 1.7 GB; 512 px: 3.8 GB |
| Pretrained EfficientNet-B3 weights | download and load OK |

| **Whole notebook on real data**: all 1,842 FGADR + the 4,105 downloaded DDR photos (split 60/20/20 artificially, so the numbers are not results) + all 757 DDR segmentation photos, 512 px and 1024 px, pretrained weights | no errors in any cell (after the float16 fix). Image preparation of 6,519 photos: 1.1 min. 1024 px: 2.8 min per epoch for 2,521 training images |

What the real-data run showed (useful for the team, not final numbers):
- **Duplicate check, old rule (pHash ≤ 4):** largest group 1,010 photos out of 6,519; it removed 47% of the DDR training photos, 37% of the validation photos and 29% of FGADR (same behaviour as the original notebook's group of 2,982).
- **Duplicate check, EDA rule (now used):** 105,496 hash candidates, 118 confirmed near-duplicates + 48 identical files; largest group 4. Removed 133 DDR train photos (4%), 13 val photos, 0 FGADR. Confirmed cross-split pairs inspected by eye: real same-eye duplicates (e.g. DDR train ↔ val) and blank ungradable photos; the strongest rejected candidates (corr just under 0.90) were different-but-similar FGADR photos, all in training. The training set grew from 2,521 to 3,962 photos and validation from 461 to 738 on this subset.
- **DDR vs FGADR look clearly different**: a simple classifier on colour/brightness/sharpness statistics separates them almost perfectly (AUC 0.998, grade-matched), before and after CLAHE. The largest differences are sharpness (FGADR much sharper, SMD ≈ 1.8) and red/colour balance (a*, SMD ≈ 0.7). This is a real domain shift worth reporting.
- **FOV detection:** 8 of 4,677 DDR photos (0.17%) fell back to the whole image, 0 of FGADR.
- A few DDR JPEGs print libjpeg warnings ("extraneous bytes before marker") but decode correctly.

Gradient checkpointing only trades speed for memory, with identical results, so it is now switched on only for GPUs under 10 GB and is not part of the experiment fingerprint.

The executed fake-data run (with all outputs and figures) is saved as `B1_grading_baseline_fixed_TESTRUN_fakedata.ipynb`.

### 4.4 Not tested yet

- **Colab-specific cells**: Drive mount, copying FGADR from Drive, downloading DDR from Hugging Face inside the notebook, packing the cache `.tar` to Drive.
- The code works on Windows-native Python too, but this laptop's Smart App Control blocks scikit-learn there, so use WSL or Colab.

---

## 5. Results of the full run (DDR + FGADR, 1024 px)

Setup: EfficientNet-B3 (ImageNet), 1024 px, DDR + FGADR training, class-weighted loss (power 0.5), max 12 epochs, early stopping on validation QWK (patience 4), EMA. Data after the leakage rules: **7,923 train / 2,487 val / 3,759 test** (DDR test, grade 5 excluded). Image preparation of 15,517 photos: about 2 min. Training: 6.8 min per epoch; no skipped steps and no float32 recomputes in any run.

### 5.1 Stage A: loss chosen on validation (seed 42)

| Loss | Best epoch | Val QWK natural | Val QWK tuned |
|---|---|---|---|
| **CE (winner)** | 8 | 0.908 | **0.934** |
| CORAL | 12 | 0.903 | 0.934 |
| Regression (Smooth-L1) | 12 | 0.907 | 0.921 |

CE and CORAL are effectively tied (0.0007 apart, below seed noise). Regression and CORAL were still improving at the 12-epoch limit; all losses had the same budget. On the test set (reported only, not used for the choice) the order was the same: CE 0.875, CORAL 0.862, regression 0.860 (tuned, seed 42).

### 5.2 Final result on the DDR test set (3,759 photos, never used for any choice)

**CE, 3-seed ensemble, flip4 TTA (chosen on validation), cut-points tuned on validation:**

| QWK (95% CI) | Macro-F1 | Accuracy | MAE | Referable sens | Referable spec | Referable AUC |
|---|---|---|---|---|---|---|
| **0.870 (0.856–0.883)** | 0.650 | 0.829 | 0.238 | 0.791 | 0.975 | 0.970 |

Per seed (single models, mean ± std over seeds 42/43/44):

| Cut-points | QWK | Macro-F1 | Accuracy | Ref. sens | Ref. spec | Ref. AUC |
|---|---|---|---|---|---|---|
| natural | 0.837 ± 0.007 | 0.685 ± 0.013 | 0.831 ± 0.008 | 0.780 ± 0.010 | 0.980 ± 0.001 | 0.963 ± 0.005 |
| tuned on validation | 0.867 ± 0.007 | 0.593 ± 0.009 | 0.820 ± 0.011 | 0.784 ± 0.002 | 0.975 ± 0.006 | 0.963 ± 0.005 |

Per-class recall of the final ensemble: No DR 0.97 · Mild 0.52 · Moderate 0.74 · Severe 0.38 · PDR 0.64.

### 5.3 Points to discuss in the report

1. **Test is lower than validation** (QWK 0.87 vs 0.93). Part of this is expected (cut-points and TTA were chosen on validation), but the natural QWK also drops (about 0.91 → 0.84), so the DDR test split appears harder than the validation split. The test numbers are the result; validation was only used for selection.
2. **Tuned cut-points trade the rare classes for QWK.** Severe recall is about 0.55–0.60 with natural cut-points but only 0.04–0.07 per seed with tuned cut-points (0.38 in the ensemble): the QWK-optimal cut-points almost never predict grade 3 (71 test photos). Tuned: higher QWK; natural: higher macro-F1. The team should decide which rule is the headline and report both.
3. **Main error: moderate predicted as no DR** (151–255 of 1,344 moderate photos depending on the seed). This limits referable sensitivity to about 0.79 and is the clinically important error; lesion information (M1–M3) is expected to help exactly here.
4. **Comparison with the original notebook:** its saved outputs stop before the test evaluation, so only validation can be compared (CE seed 42: 0.886 natural / 0.919 tuned at 512 px vs 0.908 / 0.934 here), and the validation sets differ (the old duplicate rule removed 1,014 val photos). The test set is the same in both, so the original's test QWK, if available, can be compared directly with 0.870.


## 6. Macro F1: decision rule chosen for macro F1 (no retraining)

The reported cut-points are tuned on validation **for QWK**; they push predictions to the middle grades and
lower macro F1. Using the saved predictions (`runs/ce_s*/preds_*.npz`), three other decision rules were chosen
on **validation only** and the test set was scored once per rule (script output:
`results/macroF1_decision_rules.json`).

Final ensemble (flip4 TTA, 3 seeds), DDR test:

| Decision rule (chosen on val) | Val macro F1 | Test macro F1 | Test QWK | Test acc | Test F1 per grade 0-4 |
|---|---|---|---|---|---|
| natural (argmax) | 0.711 | 0.706 | 0.848 | 0.840 | 0.92 / 0.47 / 0.79 / 0.49 / 0.87 |
| cut-points for QWK (reported FINAL) | 0.729 | 0.650 | 0.870 | 0.830 | 0.94 / 0.37 / 0.80 / 0.39 / 0.76 |
| cut-points for macro F1 | 0.737 | 0.644 | 0.875 | 0.831 | 0.94 / 0.36 / 0.80 / 0.36 / 0.76 |
| **class weights for macro F1** | **0.761** | **0.716** | **0.892** | **0.865** | 0.95 / 0.52 / 0.82 / 0.42 / 0.87 |

"Class weights" = a weight per grade multiplied onto the predicted probabilities before argmax (prior / logit
adjustment), tuned on validation for macro F1; log-weights [0, 2.35, 1.40, -0.95, 1.60].
It has the best validation macro F1, so it is also the rule validation would pick.

Per seed (no TTA), test, mean ± std: natural 0.685 ± 0.011 macro F1 / 0.837 QWK; QWK cut-points 0.593 ± 0.007 /
0.867; macro-F1 cut-points 0.675 ± 0.016 / 0.845; class weights 0.692 ± 0.019 / 0.850.

Notes: the per-seed gain of class weights over natural argmax (+0.007) is within the seed spread; the gain is
clear for the ensemble. Grade 3 stays the hardest class (F1 0.36-0.49 under every rule; only 71 test photos).
