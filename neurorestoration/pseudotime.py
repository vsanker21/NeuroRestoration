"""Diffusion pseudotime on OPC and endothelial lineages (post-stroke recovery trajectories)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from scipy.stats import spearmanr


def _subset_lineage(adata: AnnData, cell_type: str, datasets: list[str] | None = None) -> AnnData:
    mask = adata.obs["cell_type_major"].astype(str) == cell_type
    if datasets:
        mask &= adata.obs["dataset"].isin(datasets)
    sub = adata[mask].copy()
    if sub.n_obs < 200:
        raise ValueError(f"Too few {cell_type} cells ({sub.n_obs}) for pseudotime")
    return sub


def _reembed_lineage(sub: AnnData, n_pcs: int = 30, n_neighbors: int = 20) -> AnnData:
    obs = sub.obs.copy()
    if sub.raw is not None:
        sub = sub.raw.to_adata()
        sub.obs = obs.reindex(sub.obs_names)
    elif "counts" in sub.layers:
        sub.X = sub.layers["counts"].copy()
    sc.pp.normalize_total(sub, target_sum=1e4)
    sc.pp.log1p(sub)
    n_hvg = min(2000, max(500, sub.n_vars - 1))
    sc.pp.highly_variable_genes(sub, n_top_genes=n_hvg, flavor="seurat")
    sub = sub[:, sub.var["highly_variable"]].copy()
    sc.pp.scale(sub, max_value=10)
    n_comp = min(n_pcs, sub.n_obs - 1, sub.n_vars - 1)
    sc.tl.pca(sub, n_comps=n_comp)
    sc.pp.neighbors(sub, n_neighbors=n_neighbors, n_pcs=min(25, sub.obsm["X_pca"].shape[1]))
    sc.tl.umap(sub, min_dist=0.4)
    sc.tl.diffmap(sub)
    return sub


def _set_dpt_root(sub: AnnData) -> AnnData:
    """Root at sham / earliest time (restorative baseline)."""
    time = pd.to_numeric(sub.obs["time_days"], errors="coerce")
    cond = sub.obs["condition"].astype(str).str.lower()
    sham = cond.str.contains("sham", na=False)
    if sham.any():
        t_sham = time[sham]
        t0 = t_sham.min() if t_sham.notna().any() else 0
        root_mask = sham & (time.fillna(0) == t0)
    else:
        root_mask = time.fillna(999) == time.fillna(999).min()
    root_cells = np.where(root_mask.values)[0]
    sub.uns["iroot"] = int(root_cells[0] if len(root_cells) else 0)
    return sub


def run_lineage_pseudotime(
    adata: AnnData,
    cell_type: str,
    datasets: list[str] | None = None,
) -> AnnData:
    sub = _subset_lineage(adata, cell_type, datasets)
    sub = _reembed_lineage(sub)
    sub = _set_dpt_root(sub)
    sc.tl.dpt(sub, n_dcs=10)
    sub.obs["pseudotime"] = sub.obs["dpt_pseudotime"].values
    return sub


def plot_pseudotime(sub: AnnData, out_path: Path, color_keys: list[str] | None = None) -> None:
    color_keys = color_keys or ["pseudotime", "time_days", "condition", "age_group", "NPI", "dataset"]
    keys = [k for k in color_keys if k in sub.obs.columns]
    sc.pl.umap(sub, color=keys, wspace=0.35, show=False)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def pseudotime_npi_correlation(sub: AnnData) -> dict[str, float]:
    pt = pd.to_numeric(sub.obs["pseudotime"], errors="coerce")
    npi = pd.to_numeric(sub.obs["NPI"], errors="coerce")
    ok = pt.notna() & npi.notna()
    if ok.sum() < 30:
        return {"spearman_r": float("nan"), "pvalue": float("nan"), "n": int(ok.sum())}
    r, p = spearmanr(pt[ok], npi[ok])
    return {"spearman_r": float(r), "pvalue": float(p), "n": int(ok.sum())}


def subset_gse225948_ec(adata: AnnData, ages: tuple[str, ...] = ("young", "aged")) -> AnnData:
    """FACS-sorted endothelial cells from young vs aged stroke cohort (GSE225948)."""
    mask = (
        (adata.obs["dataset"].astype(str) == "GSE225948")
        & (adata.obs["cell_type_major"].astype(str) == "endothelial")
        & (adata.obs["age_group"].isin(list(ages)))
    )
    sub = adata[mask].copy()
    if sub.n_obs < 100:
        raise ValueError(f"Insufficient GSE225948 EC cells ({sub.n_obs}) for age-stratified pseudotime")
    return sub


def run_age_stratified_ec_pseudotime(
    adata: AnnData,
    ages: tuple[str, ...] = ("young", "aged"),
) -> tuple[AnnData, dict[str, AnnData], dict[str, dict[str, float]]]:
    """
    Pseudotime on GSE225948 endothelial cells, computed per age group.

    Shared embedding on all ECs, then DPT per age with sham root (tests age-dependent
    vascular recovery trajectories per project hypothesis).
    """
    sub = subset_gse225948_ec(adata, ages=ages)
    sub = _reembed_lineage(sub)
    by_age: dict[str, AnnData] = {}
    stats: dict[str, dict[str, float]] = {}
    for age in ages:
        ag = sub[sub.obs["age_group"].astype(str) == age].copy()
        if ag.n_obs < 80:
            stats[age] = {"error": f"too few cells ({ag.n_obs})"}
            continue
        ag = _set_dpt_root(ag)
        sc.tl.dpt(ag, n_dcs=10)
        ag.obs["pseudotime"] = ag.obs["dpt_pseudotime"].values
        by_age[age] = ag
        stats[age] = pseudotime_npi_correlation(ag)
        stats[age]["n_cells"] = int(ag.n_obs)
    sub.obs["pseudotime_combined"] = np.nan
    for age, ag in by_age.items():
        sub.obs.loc[ag.obs_names, "pseudotime_combined"] = ag.obs["pseudotime"].values
    return sub, by_age, stats


def plot_age_stratified_ec(
    sub: AnnData,
    by_age: dict[str, AnnData],
    out_dir: Path,
) -> None:
    """UMAP, pseudotime violins, and NPI–pseudotime scatter for young vs aged ECs."""
    import seaborn as sns

    out_dir.mkdir(parents=True, exist_ok=True)
    keys = [k for k in ["age_group", "pseudotime_combined", "condition", "time_days", "NPI"] if k in sub.obs]
    sc.pl.umap(sub, color=keys, wspace=0.35, show=False)
    plt.savefig(out_dir / "gse225948_ec_age_umap.png", dpi=150, bbox_inches="tight")
    plt.close()

    obs = sub.obs.copy()
    obs["pseudotime"] = pd.to_numeric(obs["pseudotime_combined"], errors="coerce")
    obs["time_days"] = pd.to_numeric(obs["time_days"], errors="coerce")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.violinplot(
        data=obs,
        x="time_days",
        y="pseudotime",
        hue="age_group",
        split=False,
        ax=axes[0],
        cut=0,
        inner="quartile",
    )
    axes[0].set_title("EC pseudotime by age (GSE225948)")
    sns.violinplot(
        data=obs,
        x="condition",
        y="NPI",
        hue="age_group",
        ax=axes[1],
        cut=0,
        inner="quartile",
    )
    axes[1].set_title("EC NPI by condition and age")
    fig.tight_layout()
    fig.savefig(out_dir / "gse225948_ec_age_violins.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for age, color in zip(["young", "aged"], ["#2ecc71", "#e74c3c"]):
        if age not in by_age:
            continue
        d = by_age[age].obs
        ax.scatter(
            pd.to_numeric(d["pseudotime"], errors="coerce"),
            pd.to_numeric(d["NPI"], errors="coerce"),
            s=8,
            alpha=0.35,
            label=age,
            c=color,
        )
    ax.set_xlabel("Diffusion pseudotime (sham-rooted)")
    ax.set_ylabel("NPI")
    ax.set_title("EC recovery trajectory: NPI vs pseudotime")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "gse225948_ec_npi_vs_pseudotime.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
