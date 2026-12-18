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
| M1 | shared encoder + grading head + U-Net decoder | in progress |
| M2 | M1 + uncertainty-weighted losses (Kendall) | planned |
| M3 | M2 + lesion statistics for grading | planned |
| M4 | M3 + mean-teacher pseudo-masks (stretch) | planned |
| Final | best model + flip TTA + 3-seed ensemble, DDR test + IDRiD | planned |

## Results so far (DDR test; nothing was selected on test)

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

**Unzip each one in the repository root.** The zips contain the full paths, so every `best.pt` lands in its
own run folder next to its `config.json`, logs and thresholds. Then:

```python
from shared.load_models import load_b1, load_b2
b1, cutpoints = load_b1(seed=42)    # 5 grade logits; final B1 = mean softmax of seeds 42-44 + flip4 TTA
seg = load_b2("B2F", seed=0)        # 4 lesion logits (MA, HE, EX, SE); thresholds in the run's thresholds_val.json
```

Inputs must be preprocessed as in training (B1: 1024 px FOV crop + CLAHE + ImageNet normalisation, see the B1
notebook; B2/B2F: `B2/ddr_preprocess.py`). The B1 coral/reg runs, B2 loss-lock runs and `last.pt` resume
files are not in the Release (not needed for results; they are on the training laptop).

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
| IDRiD | `data/IDRiD/` (to be added) |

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
