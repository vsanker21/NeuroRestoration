# Optional conda environments (Linux / macOS / WSL2)

Native Windows pip is **not** supported for PETSc, current SAMap (`sc-samap`), or CellOracle’s native stack.

## One-shot setup (WSL or Linux)

From the repo root:

```bash
bash scripts/setup_wsl_conda_full.sh
```

This creates/updates **two** environments (see below) and runs import checks. To refresh only the JSON artifact:

```bash
source ~/miniconda3/etc/profile.d/conda.sh   # or miniforge3
python3 scripts/write_conda_verify_json.py
```

Output: `results/advanced/conda_wsl_verify.json`.

## `neurorestoration_full` — `environment/conda_full_linux_osx.yml`

Python **3.11**, **numpy 2.x**, conda-forge **petsc4py / slepc4py**, PyPI **sc-samap** (import `samap`), **pertpy[de]** + **pydeseq2** for Milo, CellRank, scvi-tools, liana, etc.

- **SAMap**: install **`sc-samap`** from PyPI, not the legacy conda package named `samap` (that solver only supports old Python).
- **CellOracle**: **not** in this env — PyPI `celloracle` pins `numpy==1.26.4` while `pydeseq2>=0.5` requires **numpy ≥ 2**; they cannot be solved together.

## `neurorestoration_celloracle` — `environment/conda_celloracle_linux.yml`

Python **3.10**, **numpy 1.26.4**, **velocyto.py** from **bioconda** (avoids broken `pip install velocyto` builds), then **celloracle** from PyPI. Includes **setuptools 69.x** so **gimmemotifs** can import `pkg_resources` (newer setuptools removed it).

```bash
conda activate neurorestoration_celloracle
python -c "import celloracle as co; print(co.__version__)"
```

## NicheNet prior

Place the mouse ligand–target matrix under `data/nichenet_prior/` as
`ligand_target_matrix_mouse.rds` and/or `ligand_target_matrix_mouse.parquet`
(Zenodo record **7074291**).

## In-repo fallbacks when conda is not used (e.g. Windows)

| Tool            | Fallback |
|-----------------|----------|
| Milo            | `pertpy` Milo after `neurorestoration.compat_pertpy.apply_scanpy_pertpy_compat()` |
| SAMap           | `samap_align.run_samap_lite` (symbol + Harmony) |
| NicheNet prior  | Local RDS/Parquet under `data/nichenet_prior/` |
| CellOracle      | DoRothEA + in silico TF KD in `celloracle_tf.py` |
| CellRank sparse | dense Schur if petsc4py unavailable |
| LDSC / MAGMA    | `scripts/prepare_ldsc_gene_lists.py` (gene sets); harmonized sumstats are external (MEGASTROKE / GWAS Catalog / IEU OpenGWAS) |
