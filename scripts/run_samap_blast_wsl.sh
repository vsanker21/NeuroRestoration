#!/usr/bin/env bash
set -euo pipefail
PY="$HOME/miniconda3/envs/neurorestoration_full/bin/python"
export PATH="$HOME/miniconda3/envs/neurorestoration_samap_blast/bin:$PATH"
cd /mnt/e/NeuroRestoration
"$PY" scripts/run_samap_full_wsl.py 2>&1 | tee results/advanced/samap_full_run.log
