#!/usr/bin/env bash
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate neurorestoration_full
cd /mnt/e/NeuroRestoration
python -c "from neurorestoration.gpu import scvi_train_kwargs; import json; print('scvi_train_kwargs', json.dumps(scvi_train_kwargs()))"
python run_advanced_analyses.py \
  --skip-cellrank --skip-nichenet --skip-milo-augur --skip-samap --skip-tf --skip-gwas \
  2>&1 | tee results/advanced/run_latent_gpu.log
