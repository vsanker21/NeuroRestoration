# NeuroRestoration

Integrative single-cell analysis pipeline for ischaemic stroke: atlas construction, Neurorestoration Potential Index (NPI), ligand–receptor / pseudotime / cross-species modules, and advanced latent / fate / homology analyses, plus a locked Recovery Index (RI) validation stack.

## Requirements

- Python 3.10+
- See `requirements.txt`
- Optional conda environments under `environment/` for CellOracle / SAMap / full Linux+WSL stacks

## Layout

- `neurorestoration/` — core library
- `config/` — gene modules, dataset metadata, RI lock files
- `run_mouse_atlas.py` — integrative mouse atlas + NPI
- `run_extended_analysis.py` — LIANA, pseudotime, rat / cross-species modules
- `run_advanced_analyses.py` — CellRank, NicheNet, MOFA+/scVI, Milo/Augur, SAMap, TF, GWAS
- `scripts/` — validation and helper entry points
- `data/` — place input matrices here (not committed)
- `results/` — pipeline outputs (not committed)

## Quick start

```bash
pip install -r requirements.txt

# 1) Build atlas (expects matrices referenced by config/datasets_mouse.json under data/)
python run_mouse_atlas.py

# 2) Extended analyses
python run_extended_analysis.py

# 3) Advanced analyses
python run_advanced_analyses.py

# 4) Validation stack (NPI / RI / computational primary)
python scripts/run_pipeline_validation.py
```

## Citation

See `CITATION.cff`. OSF Recovery Index preregistration: https://doi.org/10.17605/OSF.IO/PVHXN
