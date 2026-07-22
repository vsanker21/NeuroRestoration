"""Ligand–receptor inference via LIANA + CellChatDB (CellChat-equivalent resource in Python)."""
from __future__ import annotations

import json
from pathlib import Path

import liana as li
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from anndata import AnnData

ROOT = Path(__file__).resolve().parents[1]

# Cell types driving neurorestoration signaling in the integrated atlas.
_LR_CELL_TYPES = [
    "endothelial",
    "opc",
    "oligodendrocyte",
    "astrocyte",
    "microglia",
    "macrophage",
    "pericyte",
    "neuron",
]


def _prepare_lr_adata(adata: AnnData, max_cells_per_type: int = 400, seed: int = 42) -> AnnData:
    """Stratified subsample + log-normalize for LIANA (CellChatDB expects expression in .X or raw)."""
    sub = adata[adata.obs["cell_type_major"].isin(_LR_CELL_TYPES)].copy()
    if sub.n_obs == 0:
        raise ValueError("No restoration-relevant cell types for LR analysis")
    rng = np.random.default_rng(seed)
    keep = []
    for ct in sub.obs["cell_type_major"].unique():
        idx = np.where(sub.obs["cell_type_major"].values == ct)[0]
        if len(idx) > max_cells_per_type:
            idx = rng.choice(idx, max_cells_per_type, replace=False)
        keep.append(idx)
    sub = sub[np.concatenate(keep)].copy()
    if sub.raw is None:
        sub.layers["counts"] = sub.X.copy()
    else:
        sub = sub.raw.to_adata()
        sub.obs = adata.obs.loc[sub.obs_names].copy()
    sc.pp.normalize_total(sub, target_sum=1e4)
    sc.pp.log1p(sub)
    return sub


def run_cellchatdb_liana(
    adata: AnnData,
    groupby: str = "cell_type_major",
    resource_name: str = "mouseconsensus",
    n_perms: int = 100,
    seed: int = 42,
) -> AnnData:
    """
    Consensus LR ranking (LIANA) using the mouse CellChatDB resource.

    CellChat is R-native; LIANA's `mouseconsensus` resource aggregates CellChatDB and
    related mouse LR databases with permutation-based scoring.
    """
    lr_adata = _prepare_lr_adata(adata, seed=seed)
    li.mt.rank_aggregate(
        lr_adata,
        groupby=groupby,
        resource_name=resource_name,
        expr_prop=0.1,
        min_cells=25,
        n_perms=n_perms,
        seed=seed,
        use_raw=False,
        key_added="liana_res",
        verbose=True,
    )
    return lr_adata


def _rank_column(df: pd.DataFrame) -> str:
    for col in ("aggregate_rank", "specificity_rank", "magnitude_rank", "lrscore"):
        if col in df.columns:
            return col
    return df.columns[-1]


def extract_liana_results(lr_adata: AnnData) -> pd.DataFrame:
    if "liana_res" not in lr_adata.uns:
        raise KeyError("Run run_cellchatdb_liana first (missing liana_res)")
    res = lr_adata.uns["liana_res"]
    if isinstance(res, pd.DataFrame):
        return res.copy()
    return pd.DataFrame(res)


def highlight_neurorestoration_lr(df: pd.DataFrame, config_path: Path | None = None) -> pd.DataFrame:
    path = config_path or ROOT / "config" / "lr_neurorestoration.json"
    focus = json.loads(path.read_text(encoding="utf-8"))["focus_interactions"]
    focus_set = {(a.upper(), b.upper()) for a, b in focus}
    lig_col = "ligand" if "ligand" in df.columns else "ligand_complex"
    rec_col = "receptor" if "receptor" in df.columns else "receptor_complex"
    df = df.copy()

    def _match_pair(lig_s: str, rec_s: str) -> bool:
        for lg, rc in focus_set:
            if lg in lig_s.upper() and rc in rec_s.upper():
                return True
        return (lig_s.upper(), rec_s.upper()) in focus_set

    df["neurorestoration_axis"] = [
        _match_pair(str(row[lig_col]), str(row[rec_col])) for _, row in df.iterrows()
    ]
    return df.sort_values(_rank_column(df))


def plot_lr_chord_summary(df: pd.DataFrame, out_path: Path, top_n: int = 25) -> None:
    """Heatmap of top LR pairs (source × target cell types) by consensus rank."""
    rank_col = _rank_column(df)
    top = df.nsmallest(top_n, rank_col).copy()
    if "source" not in top.columns or "target" not in top.columns:
        return
    lig = "ligand" if "ligand" in top.columns else "ligand_complex"
    rec = "receptor" if "receptor" in top.columns else "receptor_complex"
    top["pair"] = top[lig].astype(str) + "→" + top[rec].astype(str)
    pivot = top.pivot_table(
        index="pair",
        columns=["source", "target"],
        values=rank_col,
        aggfunc="min",
    )
    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.25)))
    sns.heatmap(pivot, cmap="viridis_r", ax=ax, cbar_kws={"label": "aggregate rank (lower = stronger)"})
    ax.set_title("Top mouse LR interactions (LIANA / CellChatDB consensus)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_focus_lr_dotplot(df: pd.DataFrame, out_path: Path, top_n: int = 30) -> None:
    rank_col = _rank_column(df)
    lig = "ligand" if "ligand" in df.columns else "ligand_complex"
    rec = "receptor" if "receptor" in df.columns else "receptor_complex"
    sub = df[df["neurorestoration_axis"]] if "neurorestoration_axis" in df.columns else df
    if sub.empty:
        sub = df.nsmallest(top_n, rank_col)
    else:
        sub = sub.nsmallest(min(top_n, len(sub)), rank_col)
    sub = sub.copy()
    sub["label"] = (
        sub[lig].astype(str)
        + "→"
        + sub[rec].astype(str)
        + " ("
        + sub["source"].astype(str)
        + "→"
        + sub["target"].astype(str)
        + ")"
    )
    fig, ax = plt.subplots(figsize=(8, max(4, len(sub) * 0.22)))
    y = np.arange(len(sub))
    score = -np.log10(sub[rank_col].clip(lower=1e-300)) if rank_col else sub.iloc[:, -1]
    ax.barh(y, score.values)
    ax.set_yticks(y)
    ax.set_yticklabels(sub["label"].tolist(), fontsize=8)
    ax.set_xlabel(f"-log10({rank_col})")
    ax.set_title("Neurorestoration-focused ligand–receptor pairs")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
