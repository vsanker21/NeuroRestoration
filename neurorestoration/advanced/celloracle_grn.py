"""Native CellOracle GRN inference on subsampled EC/OPC (WSL celloracle env)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData


def _export_top_edges(links, out_dir: Path, top_n: int = 50) -> pd.DataFrame:
    """Write celloracle_top_edges.csv from Links (uses filtered_links when available)."""
    links.filter_links()
    link_src = getattr(links, "filtered_links", None) or links.links_dict
    rows: list[pd.DataFrame] = []
    for cl in links.cluster:
        df = link_src.get(cl)
        if df is None or len(df) == 0:
            continue
        df = df.copy()
        sort_col = "coef_abs" if "coef_abs" in df.columns else "coef_mean"
        df = df.sort_values(sort_col, ascending=False).head(top_n)
        df["cluster"] = str(cl)
        rows.append(df)
    if not rows:
        return pd.DataFrame()
    edge_df = pd.concat(rows, ignore_index=True)
    edge_df.to_csv(out_dir / "celloracle_top_edges.csv", index=False)
    return edge_df


def export_top_edges_from_links_file(links_path: Path, out_dir: Path, top_n: int = 50) -> pd.DataFrame:
    """Re-export CSV from saved .celloracle.links (no GRN rerun)."""
    from celloracle.network_analysis.links_object import Links
    from celloracle.utility.hdf5_processing import load_hdf5

    links = load_hdf5(str(links_path), obj_class=Links)
    return _export_top_edges(links, out_dir, top_n=top_n)


def _prepare_ec_opc(adata: AnnData, max_cells: int = 3000) -> AnnData:
    sub = adata[adata.obs["cell_type_major"].isin(["endothelial", "opc"])].copy()
    if "counts" in sub.layers:
        sub.X = sub.layers["counts"].copy()
    sc.pp.normalize_total(sub, target_sum=1e4)
    sc.pp.log1p(sub)
    sc.pp.highly_variable_genes(sub, n_top_genes=2000, flavor="seurat")
    sub = sub[:, sub.var["highly_variable"]].copy()
    if sub.n_obs > max_cells:
        sc.pp.subsample(sub, n_obs=max_cells, random_state=42)
    sc.pp.pca(sub, n_comps=30)
    sc.pp.neighbors(sub, n_neighbors=15, n_pcs=25)
    sc.tl.umap(sub, min_dist=0.3)
    if "X_umap" not in sub.obsm:
        sub.obsm["X_umap"] = sub.obsm.get("X_umap", sub.obsm["X_pca"][:, :2])
    return sub


def run_celloracle_grn(
    adata: AnnData,
    out_dir: Path,
    max_cells: int = 3000,
    cluster_key: str = "cell_type_major",
) -> dict:
    """
    Cluster-specific GRN with CellOracle (mouse scATAC atlas base priors).

    Writes links CSV, coefficient heatmap, and report JSON.
    """
    import celloracle as co

    out_dir.mkdir(parents=True, exist_ok=True)
    sub = _prepare_ec_opc(adata, max_cells=max_cells)

    TF_info = co.data.load_TFinfo_df_mm9_mouse_atac_atlas()
    oracle = co.Oracle()
    oracle.import_anndata_as_raw_count(
        sub,
        cluster_column_name=cluster_key,
        embedding_name="X_umap",
    )
    oracle.import_TF_data(TF_info_matrix=TF_info)
    oracle.perform_PCA()
    oracle.knn_imputation()

    links = oracle.get_links(cluster_name_for_GRN_unit=cluster_key, alpha=10, verbose_level=1)
    links_path = out_dir / "celloracle_grn.celloracle.links"
    links.to_hdf5(str(links_path))

    edge_df = _export_top_edges(links, out_dir)

    sc.pl.umap(sub, color=[cluster_key, "NPI"], wspace=0.3, show=False)
    plt.savefig(out_dir / "celloracle_grn_umap.png", dpi=150, bbox_inches="tight")
    plt.close()

    report = {
        "status": "ok",
        "n_cells": int(sub.n_obs),
        "clusters": sorted(sub.obs[cluster_key].astype(str).unique().tolist()),
        "links_file": str(links_path),
        "n_top_edges_exported": int(len(edge_df)) if rows else 0,
        "celloracle_version": co.__version__,
    }
    (out_dir / "celloracle_grn_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    sub.write_h5ad(out_dir / "celloracle_grn_input.h5ad")
    return report
