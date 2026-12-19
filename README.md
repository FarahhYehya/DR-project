# Joint diabetic retinopathy grading and lesion segmentation

Deep-learning course project (instructor: Dr. Inas Yassine). One model family that **grades DR (0-4)** and
**segments four lesions** (microaneurysms MA, haemorrhages HE, hard exudates EX, soft exudates SE),
built up step by step so that every step is a controlled comparison with the one before.

- **Data:** DDR (grading + lesion masks) and FGADR (training only). IDRiD is an **external test set only**.
- **Encoder everywhere:** EfficientNet-B3 (ImageNet), 1024 px images.

## Model ladder

| Step | Model | Status |
|---|---|---|
| B1 | grading only | ✅ done (`B1/`) |
| B2 | segmentation only, U-Net, DDR masks | ✅ done (`B2/`) |
| B2F | B2 + FGADR masks | ✅ done (`B2/`) |
| M1 | shared encoder + grading head + U-Net decoder, `L_g + λ·L_s` (λ = 1.0 chosen on val) | ✅ done (`M1/`) |
| M2 | M1 + uncertainty-weighted losses (Kendall) | ✅ done (`M2/`, cluster) |
| M3 | M2 + lesion statistics for grading | ✅ done (`M3/`, cluster) |
| M4 | M3 + mean-teacher pseudo-masks (stretch) | not run (future work in the report) |
| Final | M2 (best on validation) + flip TTA + 3-seed ensemble, DDR test + IDRiD | ✅ done (`Final/`) |

**Final report (Phase III, IEEE format):** `report/main.tex` + `report/figures/` (upload both to Overleaf).
Figures are rebuilt from the saved results by `report/src/make_figures.py` and `report/src/make_qualitative.py`.

## Final results

| Final model: M2, 3 seeds + flip4 TTA | DDR test | IDRiD official test (external) |
|---|---|---|
| QWK, QWK rule / F1 rule | 0.892 / 0.895 | 0.477 / 0.509 |
| Macro F1, F1 rule | 0.724 | 0.407 |
| Referable sens / spec / AUC | 0.849 / 0.968 / 0.975 | 1.000 / 0.205 / 0.867 |
| Segmentation mean AP (MA / HE / EX / SE) | 0.377 (0.14 / 0.49 / 0.55 / 0.33) | 0.581 (0.31 / 0.57 / 0.80 / 0.64) |

Joint training improved grading over B1 (ensemble QWK 0.896 vs 0.870, paired-bootstrap CI +0.016 to +0.034) but
lowered segmentation versus B2F (mean AP 0.349 vs 0.407); M2 = M1 within noise; M3 did not help. All numbers:
`Final/results_M2/`, `M1/runs/*/M1_summary.json`, `M2/runs/*/M2_summary.json`, `M3/runs/*/M3_summary.json`, and the report.

## Baseline results (DDR test; nothing was selected on test)

**B1 grading** (3,759 test photos; CE loss, 3-seed ensemble + flip4 TTA):

| Decision rule (chosen on validation) | QWK | Macro F1 | Accuracy | Referable AUC |
|---|---|---|---|---|
| cut-points tuned for QWK | 0.870 | 0.650 | 0.829 | 0.970 |
| class weights tuned for macro F1 | **0.892** | **0.716** | **0.865** | 0.970 |

Single models (mean ± std of 3 seeds): QWK 0.867 ± 0.006 (QWK rule). Details: `B1/CHANGELOG.md`.

**B2 / B2F segmentation** (225 test photos; pixel AP per lesion, mean of 3 seeds, no TTA):

| | MA | HE | EX | SE | Mean AP |
|---|---|---|---|---|---|
| B2 (DDR masks) | 0.17 | 0.39 | 0.60 | 0.39 | 0.384 ± 0.015 |
| B2F (+ FGADR masks) | 0.16 | 0.48 | 0.61 | 0.39 | 0.407 ± 0.004 |

Final row (ensemble + TTA): about 0.44 for both. For reference, RTNet reports 0.34 mean AUC-PR on the same test
set. Validation was much higher (~0.60): the DDR segmentation test split has fewer MA/SE cases and coarser
masks. Details: `B2/runs/eval_test/README.md`.

## Repository layout

```
eda/                         team EDA notebook (duplicate rule comes from here)
B1/                          grading baseline
  B1_grading_baseline_fixed.ipynb      full run with outputs (section 14 = macro-F1 rule)
  B1_grading_baseline_fixed_TESTRUN_fakedata.ipynb   end-to-end test on synthetic data
  CHANGELOG.md               every fix, self-tests, real-data checks, results
  src/                       B1_fixed.py (notebook source, "# %%" cells), py_to_ipynb.py, make_fake_data.py
  DR_B1_out/                 splits, duplicate check, QA, experiments/<id>/{experiment.json, results/, runs/}
  figures/
B2/                          segmentation baselines
  02_B2_seg_unet_ddr.ipynb, 02_B2F_seg_unet_ddr_fgadr.ipynb
  ddr_preprocess.py, seg_b2.py  modules written by the notebooks
  start_b2.sh                starts JupyterLab with the laptop paths
  runs/                      per run: config, logs, val thresholds, export manifest; G2 loss decision;
                             eval_test/ = DDR test scores
  figures/
M1/                          M1_multitask_fixed.ipynb (run here), runs/M1_602e38d5a9/ (results, predictions)
M2/, M3/                     executed notebooks from the cluster + runs/ (results, val/test predictions)
Final/                       Final_M2.ipynb (source src/final_m2.py): M2 ensemble on DDR test + IDRiD; results_M2/
report/                      final IEEE paper (main.tex), figures/, src/ (figure scripts)
shared/                      for M1-M4
  M1_split.csv               one split file for grading and segmentation
  decision_rules.py          both B1 decision rules (QWK cut-points, macro-F1 class weights)
  load_models.py             load the trained B1 / B2 / B2F weights (see "Trained models")
archive/originals/           the teammates' original notebooks, unchanged
```

Not in git (see `.gitignore`): datasets, image caches, model weights (`*.pt`, they are in the Release, see below),
exported probability maps, zips sent to the team.

## Trained models (download from Releases)

The weights are too large for the repository itself, so they are attached to the GitHub **Release**
`baselines-v1` (repository page → *Releases*). Each zip holds the 3 seeds of one final model:

| File | Contents | Size |
|---|---|---|
| `B1_weights.zip` | B1 grading, CE loss, seeds 42 / 43 / 44 (EMA weights, best validation epoch) | 130 MB |
| `B2_weights.zip` | B2 segmentation (DDR masks), seeds 0 / 1 / 2 (best validation step) | 160 MB |
| `B2F_weights.zip` | B2F segmentation (DDR + FGADR masks), seeds 0 / 1 / 2 | 160 MB |
| `M1_weights.zip` | M1 joint model, λ = 1.0, seeds 42 / 43 / 44 (EMA, best validation score) | 160 MB |
| `M2_weights.zip` | M2 = **final model**, seeds 42 / 43 / 44 (needed by `Final/Final_M2.ipynb`) | 160 MB |

**Unzip each one in the repository root.** The zips contain the full paths, so every `best.pt` lands in its
own run folder next to its `config.json`, logs and thresholds. Then:

```python
from shared.load_models import load_b1, load_b2
b1, cutpoints = load_b1(seed=42)    # 5 grade logits; final B1 = mean softmax of seeds 42-44 + flip4 TTA
seg = load_b2("B2F", seed=0)        # 4 lesion logits (MA, HE, EX, SE); thresholds in the run's thresholds_val.json
```

Inputs must be preprocessed as in training (B1: 1024 px FOV crop + CLAHE + ImageNet normalisation, see the B1
notebook; B2/B2F: `B2/ddr_preprocess.py`). The B1 coral/reg runs, B2 loss-lock runs and `last.pt` resume
files are not in the Release (not needed for results; they are on the training laptop). M1/M2 checkpoints load into
the network defined in `Final/src/final_m2.py` (`M2Net`; M1 is the same without `log_var`). M3 weights stayed on the
cluster.

## Rules every model follows

1. **Same split for all models:** `shared/M1_split.csv` (grading: B1 cohort, segmentation: DDR official split).
   Near-duplicates (team EDA rule: pHash ≤ 8 and dHash ≤ 10, confirmed by vessel-pattern correlation ≥ 0.90)
   never cross splits.
2. **Validation for every choice** (loss, checkpoint, thresholds, TTA, decision rule); **test scored once**.
3. **IDRiD is never used for training.**
4. 3 seeds per model, mean ± std; paired bootstrap for model-vs-model comparisons.
5. Never weighted loss and balanced sampler together; unknown FGADR labels are never dropped silently.

## Data (not included)

| Dataset | Expected location |
|---|---|
| DDR | `~/dr-data/DDR/` (`DR_grading/`, `lesion_segmentation/`) |
| FGADR | `data/FGADR/fgadr_extracted/` (folder with `metadata.csv`) |
| IDRiD | `data/IDRiD/` (official parts A and B from IEEE DataPort, DOI 10.21227/H25W98, unzipped) |

## Environment

WSL2 Ubuntu, Python 3.14, CUDA GPU (runs were done on an RTX 5070 Ti Laptop, 12 GB). Packages: `requirements.txt`.

```bash
python3 -m venv ~/venvs/dr-project && source ~/venvs/dr-project/bin/activate
pip install -r requirements.txt
```

## How to run

- **B1:** open `B1/B1_grading_baseline_fixed.ipynb` from JupyterLab started in the repository folder; set the
  data paths in the config cell (`LOCAL_DDR_ROOT`, `LOCAL_FGADR_ROOT`) and run all (~7 h for the full run).
  The notebook is generated from `B1/src/B1_fixed.py`:
  `python B1/src/py_to_ipynb.py B1/src/B1_fixed.py B1/B1_grading_baseline_fixed.ipynb` (this overwrites the outputs).
- **B2 / B2F:** `bash B2/start_b2.sh` (edit the paths inside first), open the notebook, run all with the default
  `RUN` (smoke test), then set `RUN = dict(smoke=False, lock=True, full=True, export=True)` (B2F: `lock=False`).
  About 2 h for B2, 1.5 h for B2F.
- **M1:** open `M1/M1_multitask_fixed.ipynb` and run all (needs B2's cache; ~6.5 min per epoch, 4 runs).
- **Final:** unzip `M2_weights.zip` in the repo root, open `Final/Final_M2.ipynb`, run all (~15-20 min, no
  training; builds the IDRiD cache in `~/idrid_cache/` on the first run).
