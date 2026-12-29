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
- `results/headline_numbers.json` — latest reported atlas and validation numbers

## Latest headline numbers

- Integrative mouse atlas: 154,559 cells from 28 libraries
- Adult time-course library-mean repair score: 0.021 (sham) to 0.066 (day 7)
- Microglia mean repair score after the oligodendrocyte coverage caveat: 0.325
- Young-adult microglia: 0.475 (sham) and 0.357 (stroke)
- Locked sham-inclusive immune-module null: Spearman ρ = 0.107 versus null 0.036
- Stroke-only sensitivity: ρ = 0.064 versus null 0.073
- Rat severe-stroke all-cell repair score: 0.061
- Rat neuron fraction: 86.8% sham versus 59.8% severe
- Rat oligodendrocyte repair score: 0.401 to 0.511; microglia: 0.017 to 0.161
- Tgfb1 ligand activity: 0.069
- Klf2 source of 13 of 15 strongest endothelial links; Slco1a4 coefficient 0.696
- Recovery Index versus repair score: Spearman ρ = 0.82
- External cohort GSE171393: 16,502 cells; remyelination genes 15/16; ρ = 0.74, P = 0.001
- Shared-gene check: 6,100 atlas genes, ρ = 1.000; remyelination still 3/16
- GSE208605 immune-pathology subset: n = 9 versus 11, P = 0.0098
- Mouse–rat module-profile permutation: P = 0.33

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
