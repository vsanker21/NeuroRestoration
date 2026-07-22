"""Milo-style neighbourhood differential abundance + Augur age-discriminability."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from scipy.stats import fisher_exact
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict


def _embed(sub: AnnData) -> AnnData:
    if sub.raw is not None:
        sub = sub.raw.to_adata()
    sc.pp.normalize_total(sub, target_sum=1e4)
    sc.pp.log1p(sub)
    sc.pp.highly_variable_genes(sub, n_top_genes=1500, flavor="seurat")
    sub = sub[:, sub.var["highly_variable"]].copy()
    sc.pp.scale(sub, max_value=10)
    sc.tl.pca(sub, n_comps=30)
    sc.pp.neighbors(sub, n_neighbors=30, n_pcs=25)
    return sub


def run_milo_age(
    adata: AnnData,
    out_dir: Path,
    cohort_dataset: str = "GSE225948",
    compare_col: str = "age_group",
    levels: tuple[str, str] = ("young", "aged"),
    k: int = 30,
    n_sample: int = 5000,
) -> pd.DataFrame:
    """
    Legacy Fisher kNN neighbourhood skew (fast diagnostic).

    For publication-grade Milo, use `run_milo_pertpy` (pertpy + PyDESeq2) after
    `neurorestoration.compat_pertpy.apply_scanpy_pertpy_compat()`.
    """
    mask = adata.obs["dataset"].astype(str) == cohort_dataset
    mask &= adata.obs[compare_col].isin(levels)
    sub = adata[mask].copy()
    if sub.n_obs > n_sample:
        sc.pp.subsample(sub, n_obs=n_sample, random_state=42)
    sub = _embed(sub)

    conn = sub.obsp["connectivities"]
    nhood_logfc = []
    nhood_p = []
    for i in range(sub.n_obs):
        nb = conn[i].nonzero()[1]
        if len(nb) < 5:
            nhood_logfc.append(0.0)
            nhood_p.append(1.0)
            continue
        ages = sub.obs[compare_col].iloc[nb]
        a = int((ages == levels[1]).sum())
        b = int((ages == levels[0]).sum())
        ref_a = int((sub.obs[compare_col] == levels[1]).sum())
        ref_b = int((sub.obs[compare_col] == levels[0]).sum())
        table = [[a, ref_a - a], [b, ref_b - b]]
        odds, p = fisher_exact(table)
        nhood_logfc.append(np.log2((a + 1) / (b + 1)))
        nhood_p.append(p)

    sub.obs["milo_logFC_age"] = nhood_logfc
    sub.obs["milo_pval_age"] = nhood_p
    sub.obs["milo_sig"] = np.array(nhood_p) < 0.05
    sub.write_h5ad(out_dir / "milo_nhoods.h5ad")
    sc.pl.umap(sub, color=["milo_logFC_age", "milo_sig", compare_col, "cell_type_major"], show=False)
    plt.savefig(out_dir / "milo_umap.png", dpi=150, bbox_inches="tight")
    plt.close()

    agg = (
        sub.obs.groupby("cell_type_major", observed=True)
        .agg(
            mean_logFC=("milo_logFC_age", "mean"),
            frac_sig=("milo_sig", "mean"),
            n_cells=("milo_logFC_age", "count"),
        )
        .reset_index()
    )
    agg.to_csv(out_dir / "milo_by_celltype.csv", index=False)
    return agg


def run_augur(
    adata: AnnData,
    out_dir: Path,
    compare_col: str = "age_group",
    levels: tuple[str, str] = ("young", "aged"),
    min_cells: int = 100,
    max_cells_per_type: int = 2000,
) -> pd.DataFrame:
    """
    Augur: per cell type, how well does expression predict age (AUC)?

    High AUC = cell type is composition-independent age-discriminative (state effect).
    Low AUC = age differences mostly compositional elsewhere.
    """
    sub = adata[adata.obs[compare_col].isin(levels)].copy()
    if sub.raw is not None:
        expr = sub.raw.to_adata()
        expr.obs = sub.obs.copy()
    else:
        expr = sub
    sc.pp.normalize_total(expr, target_sum=1e4)
    sc.pp.log1p(expr)
    y_all = (expr.obs[compare_col] == levels[1]).astype(int).values

    rows = []
    for ct in expr.obs["cell_type_major"].unique():
        m = expr.obs["cell_type_major"] == ct
        if m.sum() < min_cells:
            continue
        e = expr[m].copy()
        if e.n_obs > max_cells_per_type:
            sc.pp.subsample(e, n_obs=max_cells_per_type, random_state=42)
        y = (e.obs[compare_col] == levels[1]).astype(int).values
        if len(np.unique(y)) < 2:
            continue
        X = e.X.toarray() if hasattr(e.X, "toarray") else np.asarray(e.X)
        clf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)
        try:
            proba = cross_val_predict(clf, X, y, cv=3, method="predict_proba")[:, 1]
            auc = roc_auc_score(y, proba)
        except Exception:
            auc = float("nan")
        rows.append({"cell_type_major": ct, "augur_auc": auc, "n_cells": int(e.n_obs)})
    df = pd.DataFrame(rows).sort_values("augur_auc", ascending=False)
    df.to_csv(out_dir / "augur_auc.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(df["cell_type_major"], df["augur_auc"], color="#4a90d9")
    ax.axvline(0.5, color="gray", linestyle="--")
    ax.set_xlabel("Augur AUC (age discriminability within cell type)")
    ax.set_title("State vs composition: higher AUC = intrinsic age signal")
    fig.tight_layout()
    fig.savefig(out_dir / "augur_auc_bar.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return df
