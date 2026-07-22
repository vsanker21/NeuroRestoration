"""CellRank + Palantir fate analysis on OPC and EC lineages (age-stratified)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData

from ..pseudotime import _reembed_lineage, _set_dpt_root, _subset_lineage


def _prepare_lineage(adata: AnnData, cell_type: str, datasets: list[str] | None, max_cells: int) -> AnnData:
    sub = _subset_lineage(adata, cell_type, datasets)
    if sub.n_obs > max_cells:
        sc.pp.subsample(sub, n_obs=max_cells, random_state=42)
    return _reembed_lineage(sub)


def run_cellrank(
    adata: AnnData,
    cell_type: str,
    out_dir: Path,
    datasets: list[str] | None = None,
    max_cells: int = 8000,
) -> dict:
    import cellrank as cr

    petsc4py_status = "absent"
    try:
        import petsc4py  # noqa: F401

        petsc4py_status = "importable (PETSc-backed linear algebra where used)"
    except ImportError:
        petsc4py_status = "absent (CellRank dense Schur / slower but valid)"

    sub = _prepare_lineage(adata, cell_type, datasets, max_cells)
    sub = _set_dpt_root(sub)
    sc.tl.dpt(sub, n_dcs=15)
    sub.obs["dpt_pseudotime"] = sub.obs["dpt_pseudotime"].astype(float)

    ck = cr.kernels.ConnectivityKernel(sub)
    ck.compute_transition_matrix()
    pk = cr.kernels.PseudotimeKernel(sub, time_key="dpt_pseudotime")
    pk.compute_transition_matrix()
    kernel = 0.8 * ck + 0.2 * pk
    g = cr.estimators.GPCCA(kernel)
    g.compute_schur(n_components=15)
    n_states = max(2, min(5, sub.n_obs // 200))
    g.compute_macrostates(n_states=n_states)
    g.predict_terminal_states()
    g.compute_fate_probabilities()
    macro = g.macrostates
    fate = g.fate_probabilities
    if hasattr(macro, "reindex"):
        sub.obs["macrostates"] = macro.reindex(sub.obs_names).astype(str).values
    else:
        sub.obs["macrostates"] = np.asarray(macro).astype(str)
    names = getattr(fate, "names", [f"macro_{i}" for i in range(fate.X.shape[1])])
    for i, name in enumerate(names):
        sub.obs[f"fate_{name}"] = fate.X[:, i]

    # CellRank 2.0.7 + anndata 0.12: some lineage obsm keys fail h5py IO (elem= kwarg).
    for key in list(sub.obsm.keys()):
        if "macrostates" in key or "lineage" in key or "fwd" in key:
            del sub.obsm[key]
    sub.write_h5ad(out_dir / f"{cell_type}_cellrank.h5ad")
    _plot_cellrank_age(sub, cell_type, out_dir)
    stats = _fate_by_age(sub)
    return {
        "cell_type": cell_type,
        "method": "CellRank GPCCA",
        "n_cells": int(sub.n_obs),
        "petsc4py": petsc4py_status,
        **stats,
    }


def _plot_cellrank_age(sub: AnnData, cell_type: str, out_dir: Path) -> None:
    fate_cols = [c for c in sub.obs.columns if c.startswith("fate_")]
    colors = ["macrostates", "dpt_pseudotime"] + fate_cols[:3]
    colors = [c for c in colors if c in sub.obs.columns]
    if "age_group" in sub.obs.columns:
        colors.append("age_group")
    sc.pl.umap(sub, color=colors, wspace=0.35, show=False)
    plt.savefig(out_dir / f"{cell_type}_cellrank_umap.png", dpi=150, bbox_inches="tight")
    plt.close()


def _fate_by_age(sub: AnnData) -> dict:
    fate_cols = [c for c in sub.obs.columns if c.startswith("fate_")]
    out: dict = {}
    if "age_group" not in sub.obs.columns or not fate_cols:
        return out
    for age in sub.obs["age_group"].dropna().unique():
        m = sub.obs["age_group"] == age
        if m.sum() < 30:
            continue
        out[f"mean_fate_{age}"] = {c: float(sub.obs.loc[m, c].mean()) for c in fate_cols}
    return out


def run_palantir(
    adata: AnnData,
    cell_type: str,
    out_dir: Path,
    datasets: list[str] | None = None,
    max_cells: int = 5000,
) -> dict:
    import palantir

    sub = _prepare_lineage(adata, cell_type, datasets, max_cells)
    sub = _set_dpt_root(sub)
    root_name = sub.obs_names[sub.uns["iroot"]]

    dm = palantir.utils.run_diffusion_maps(sub, n_components=10, knn=15)
    ms = palantir.utils.determine_multiscale_space(dm)
    pr = palantir.core.run_palantir(
        ms,
        early_cell=root_name,
        num_waypoints=min(120, max(10, sub.n_obs // 10)),
    )
    sub.obs["palantir_pseudotime"] = pr.pseudotime.reindex(sub.obs_names).values
    sub.obs["palantir_entropy"] = pr.entropy.reindex(sub.obs_names).values
    if hasattr(pr, "branch_probs") and pr.branch_probs is not None and len(pr.branch_probs.columns):
        for br in pr.branch_probs.columns:
            sub.obs[f"palantir_{br}"] = pr.branch_probs[br].reindex(sub.obs_names).values

    sub.write_h5ad(out_dir / f"{cell_type}_palantir.h5ad")
    sc.pl.umap(
        sub,
        color=["palantir_pseudotime", "palantir_entropy", "age_group", "NPI"],
        wspace=0.35,
        show=False,
    )
    plt.savefig(out_dir / f"{cell_type}_palantir_umap.png", dpi=150, bbox_inches="tight")
    plt.close()
    return {
        "cell_type": cell_type,
        "method": "Palantir",
        "n_cells": int(sub.n_obs),
        "branch_probs": list(pr.branch_probs.columns) if hasattr(pr, "branch_probs") and pr.branch_probs is not None else [],
    }
