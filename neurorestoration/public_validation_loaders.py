"""Load supplementary public validation GEO cohorts (not in integrative atlas)."""
from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from scipy.io import mmread
from scipy.sparse import csr_matrix

from .annotate import annotate_sample
from .cache_paths import external_data_root
from .qc import preprocess_sample
from .recovery_index import compute_recovery_index

ROOT = Path(__file__).resolve().parents[1]


def _validation_cfg() -> dict:
    return json.loads((ROOT / "config" / "public_validation_datasets.json").read_text(encoding="utf-8"))


def _cohort_dir(name: str) -> Path:
    return external_data_root() / "geo" / name


def load_gse275939() -> AnnData:
    """GSE275939: SVZ NSPC + microglia, photothrombotic stroke d1/d7."""
    base = _cohort_dir("svz_stroke_scrna_2024")
    supp = base / "supplementary"
    mat = supp / "GSE275939_svz_mat.mtx.gz"
    if not mat.exists():
        raise FileNotFoundError(f"provide the required input matrices under data/: missing {mat}")

    with gzip.open(mat, "rb") as f:
        x = csr_matrix(mmread(f)).T
    genes = pd.read_csv(supp / "GSE275939_genes.tsv.gz", header=None, sep="\t")
    gene_names = genes.iloc[:, 1].astype(str).values if genes.shape[1] > 1 else genes.iloc[:, 0].astype(str).values
    barcodes = pd.read_csv(supp / "GSE275939_barcodes.tsv.gz", header=None, sep="\t")[0].astype(str)
    meta = pd.read_csv(supp / "GSE275939_metadata.tsv.gz", sep="\t")
    if "barcode" in meta.columns:
        meta = meta.set_index("barcode")

    x = x[: len(barcodes), : len(gene_names)]
    adata = AnnData(X=x, obs=pd.DataFrame(index=barcodes.values), var=pd.DataFrame(index=gene_names))
    adata.var_names_make_unique()
    adata.obs_names_make_unique()

    obs_meta = meta.reindex(adata.obs_names)
    for col in meta.columns:
        adata.obs[col] = obs_meta[col].values

    adata.obs["dataset"] = "GSE275939"
    ident = adata.obs.get("orig.ident", pd.Series("", index=adata.obs_names)).astype(str).str.lower()
    adata.obs["condition"] = np.where(ident.str.contains("ctrl|sham|control|sctrl"), "sham", "stroke")
    time_map = {"s1d": 1, "s7d": 7, "sctrl": 0}
    td = []
    for v in ident:
        t = 0
        for k, d in time_map.items():
            if v.startswith(k) or k in v:
                t = d
                break
        td.append(t)
    adata.obs["time_days"] = td
    adata.obs["sample_id"] = adata.obs.get("orig.ident", adata.obs_names).astype(str)
    ct = adata.obs.get("celltype", adata.obs.get("cell_type", pd.Series("microglia", index=adata.obs_names))).astype(str).str.lower()
    adata.obs["cell_type_major"] = np.select(
        [ct.str.contains("micro"), ct.str.contains("opc|oligo|nspc|stem|astro"), ct.str.contains("endo")],
        ["microglia", "opc", "endothelial"],
        default="microglia",
    )
    adata = preprocess_sample(adata)
    return adata


def score_ri_by_sample(adata: AnnData) -> pd.DataFrame:
    adata = compute_recovery_index(adata)
    from .recovery_index import aggregate_animal_ri

    return aggregate_animal_ri(adata)
