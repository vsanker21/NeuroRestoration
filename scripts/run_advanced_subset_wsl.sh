#!/usr/bin/env bash
set -euo pipefail
PY="$HOME/miniconda3/envs/neurorestoration_full/bin/python"
cd /mnt/e/NeuroRestoration
"$PY" run_advanced_analyses.py \
  --skip-nichenet --skip-milo-augur --skip-samap --skip-tf --skip-gwas \
  2>&1 | tee results/advanced/cellrank_latent_rerun.log
