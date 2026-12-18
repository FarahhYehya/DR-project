#!/bin/bash
# Start JupyterLab for the B2 / B2F notebooks on this laptop (WSL), with local paths instead of the cluster/Colab ones.
# The notebooks read these settings from the environment, so the notebooks themselves are unchanged.
source ~/venvs/dr-project/bin/activate
cd /mnt/d/Kolya/Tasks/DR-project/B2

# training: preprocessed cache (fast Linux disk) and run folders (on D:, visible from Windows)
export B2_NB_OVERRIDES='{"cache_dir": "/home/farah/b2_cache", "runs_dir": "/mnt/d/Kolya/Tasks/DR-project/B2/runs", "num_workers": 8}'
# preprocessing (Part A): the DDR you downloaded; 12 parallel workers so the 15 GB of WSL memory is enough
export DDR_PRE_OVERRIDES='{"data_root": "/home/farah/dr-data/DDR", "n_jobs": 12}'
# B2F only: the local FGADR folder
export B2_NB_FGADR='{"fgadr_root": "/mnt/d/Kolya/Tasks/DR-project/data/FGADR/fgadr_extracted", "n_jobs": 12}'
# name recorded in each run
export B2_NB_COLAB='{"account": "laptop"}'
# everything (DDR, encoder weights) is already on disk: no internet needed
export HF_HUB_OFFLINE=1

jupyter lab
