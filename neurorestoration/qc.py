"""Quality control per project outline (min genes, MT%, doublet-aware filtering)."""
from __future__ import annotations

import scanpy as sc
from anndata import AnnData


def annotate_qc(adata: AnnData, organism: str = "mouse") -> AnnData:
    adata.var["mt"] = adata.var_names.str.match(r"^(mt-|MT-|Mt-)", case=False)
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
    return adata


def filter_cells(
    adata: AnnData,
    min_genes: int = 300,
    max_pct_mt: float = 15.0,
    max_genes: int | None = 6000,
) -> AnnData:
    sc.pp.filter_cells(adata, min_genes=min_genes)
    adata = adata[adata.obs["pct_counts_mt"] < max_pct_mt].copy()
    if max_genes is not None:
        adata = adata[adata.obs["n_genes_by_counts"] < max_genes].copy()
    sc.pp.filter_genes(adata, min_cells=10)
    return adata


def preprocess_sample(adata: AnnData) -> AnnData:
    adata = annotate_qc(adata)
    adata = filter_cells(adata)
    return adata
