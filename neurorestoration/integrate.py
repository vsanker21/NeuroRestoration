"""Batch integration with Harmony (project outline: Seurat/Harmony/scVI options)."""
from __future__ import annotations

import numpy as np
import scanpy as sc
from anndata import AnnData

try:
    import harmonypy as hm
except ImportError as e:
    hm = None  # type: ignore
    _HARMONY_ERR = e
else:
    _HARMONY_ERR = None


def concat_atlas(adatas: list[AnnData]) -> AnnData:
    for ad in adatas:
        ad.obs["batch"] = ad.obs["dataset"].astype(str) + "_" + ad.obs["sample_id"].astype(str)
    return sc.concat(adatas, join="inner", label="atlas_index", index_unique="-", merge="same")


def normalize_hvg(adata: AnnData, n_top_genes: int = 3000) -> AnnData:
    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes, batch_key="dataset", flavor="seurat")
    adata.raw = adata
    adata = adata[:, adata.var["highly_variable"]].copy()
    return adata


def run_pca_harmony(adata: AnnData, n_pcs: int = 50, harmony_key: str = "dataset") -> AnnData:
    if hm is None:
        raise ImportError("harmonypy is required for integration") from _HARMONY_ERR
    sc.pp.scale(adata, max_value=10)
    sc.tl.pca(adata, n_comps=n_pcs, svd_solver="arpack")
    meta = adata.obs[[harmony_key]].copy()
    ho = hm.run_harmony(adata.obsm["X_pca"], meta, harmony_key, max_iter_harmony=20)
    adata.obsm["X_pca_harmony"] = np.asarray(ho.Z_corr.T)
    return adata


def cluster_embed(adata: AnnData, resolution: float = 1.0) -> AnnData:
    sc.pp.neighbors(adata, use_rep="X_pca_harmony", n_neighbors=15, n_pcs=40)
    sc.tl.umap(adata, min_dist=0.3)
    sc.tl.leiden(adata, resolution=resolution, key_added="leiden_global")
    return adata


def integrate_atlas(adatas: list[AnnData]) -> AnnData:
    adata = concat_atlas(adatas)
    adata = normalize_hvg(adata)
    adata = run_pca_harmony(adata)
    adata = cluster_embed(adata)
    return adata
