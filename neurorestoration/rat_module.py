"""Rat glial snRNA-seq module (GSE250245) and cross-species comparison with mouse GSE233813."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from anndata import AnnData

from .annotate import annotate_sample
from .integrate import cluster_embed, concat_atlas, normalize_hvg, run_pca_harmony
from .loaders import discover_10x_samples, load_dataset
from .npi import compute_npi, load_gene_modules
from .orthologs import harmonize_symbols, ortholog_overlap_stats
from .qc import preprocess_sample

ROOT = Path(__file__).resolve().parents[1]


def load_rat_config(path: Path | None = None) -> dict[str, Any]:
    path = path or ROOT / "config" / "datasets_rat.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_gse250245(name: str, cfg: dict[str, Any]) -> dict[str, Any]:
    cond_map = cfg.get("parse", {}).get("condition", {})
    hemi_map = cfg.get("parse", {}).get("hemisphere", {})
    condition = "stroke"
    stroke_grade = "unknown"
    for key, val in cond_map.items():
        if key in name:
            condition = "sham" if val == "sham" else "stroke"
            stroke_grade = val if val != "sham" else "na"
            break
    hemisphere = "unknown"
    for key, val in hemi_map.items():
        if key in name:
            hemisphere = val
            break
    return {
        "condition": condition,
        "stroke_grade": stroke_grade,
        "hemisphere": hemisphere,
        "time_days": cfg.get("parse", {}).get("time_days", 2),
        "age_group": "adult",
        "organism": "rat",
    }


def load_rat_samples(root: Path | None = None) -> list[AnnData]:
    root = root or ROOT
    cfg = load_rat_config()
    base = root / cfg["path"]
    adatas: list[AnnData] = []
    for prefix in discover_10x_samples(base):
        name = Path(prefix).name
        from .loaders import _read_10x_mtx

        adata = _read_10x_mtx(Path(prefix))
        adata = harmonize_symbols(adata)
        meta = _parse_gse250245(name, cfg)
        for k, v in meta.items():
            adata.obs[k] = v
        adata.obs["sample_id"] = name
        adata.obs["gsm"] = name.split("_")[0] if name.startswith("GSM") else name
        adata.obs["dataset"] = cfg["id"]
        adata.obs["study_role"] = "rat_glial_48h"
        adatas.append(adata)
    return adatas


def build_rat_atlas(adatas: list[AnnData]) -> AnnData:
    processed = []
    for ad in adatas:
        ad = preprocess_sample(ad)
        if ad.n_obs < 100:
            continue
        # Override allowed types for rat glial cohort
        ad.obs["dataset"] = "GSE250245"
        annotate_sample(ad)
        processed.append(ad)
    if not processed:
        raise ValueError("No rat samples passed QC")
    atlas = concat_atlas(processed)
    atlas = normalize_hvg(atlas, n_top_genes=2000)
    # Single-species: Harmony on sample batch
    atlas = run_pca_harmony(atlas, harmony_key="sample_id")
    atlas = cluster_embed(atlas, resolution=0.6)
    atlas = compute_npi(atlas)
    return atlas


def mouse_glial_reference(adata: AnnData) -> AnnData:
    """Mouse glial timecourse (GSE233813) for matched cross-species comparison."""
    sub = adata[adata.obs["dataset"] == "GSE233813"].copy()
    if sub.n_obs == 0:
        raise ValueError("GSE233813 not found in mouse atlas")
    return sub


def module_score_summary(adata: AnnData) -> pd.DataFrame:
    cols = [c for c in adata.obs.columns if c.startswith("npi_") and c != "NPI"]
    meta = ["dataset", "condition", "time_days", "stroke_grade", "hemisphere", "cell_type_major"]
    meta = [c for c in meta if c in adata.obs.columns]
    df = adata.obs[meta + cols + ["NPI"]].copy()
    agg_cols = [c for c in meta if c not in ("cell_type_major",)]
    return df.groupby(meta, observed=True).agg("mean").reset_index()


def cross_species_module_comparison(
    mouse_atlas: AnnData,
    rat_atlas: AnnData,
) -> pd.DataFrame:
    """
    Compare curated NPI module scores: mouse GSE233813 vs rat GSE250245.

    Rat = 48 h post-pMCAO (time_days=2); mouse d1/d3 bracket subacute recovery.
    """
    mouse = mouse_glial_reference(mouse_atlas)
    modules = list(load_gene_modules()["modules"].keys())
    score_cols = [f"npi_{m}" for m in modules if f"npi_{m}" in mouse.obs.columns]

    m = mouse.obs.copy()
    m["species"] = "mouse"
    m["cohort"] = "GSE233813"
    r = rat_atlas.obs.copy()
    r["species"] = "rat"
    r["cohort"] = "GSE250245"

    combined = pd.concat([m, r], ignore_index=True)
    # Harmonized condition labels for plotting
    combined["group_label"] = (
        combined["species"].astype(str)
        + "_"
        + combined["condition"].astype(str)
        + "_d"
        + combined["time_days"].astype(str).str.replace(".0", "", regex=False)
    )
    if "stroke_grade" in combined.columns:
        combined.loc[combined["stroke_grade"].notna() & (combined["stroke_grade"] != "na"), "group_label"] = (
            combined["species"].astype(str) + "_" + combined["stroke_grade"].astype(str)
        )

    summary = combined.groupby(["species", "group_label"], observed=True)[score_cols + ["NPI"]].mean().reset_index()
    return summary, ortholog_overlap_stats(mouse.var_names.tolist(), rat_atlas.var_names.tolist())


def plot_cross_species_modules(summary: pd.DataFrame, out_path: Path) -> None:
    modules = [c for c in summary.columns if c.startswith("npi_")]
    long = summary.melt(
        id_vars=["species", "group_label"],
        value_vars=modules + (["NPI"] if "NPI" in summary.columns else []),
        var_name="module",
        value_name="score",
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=long, x="module", y="score", hue="group_label", ax=ax)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right")
    ax.set_title("Cross-species neurorestoration modules (mouse GSE233813 vs rat GSE250245)")
    ax.set_ylabel("Mean module score")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_cross_species_heatmap(summary: pd.DataFrame, out_path: Path) -> None:
    modules = [c for c in summary.columns if c.startswith("npi_") or c == "NPI"]
    mat = summary.set_index("group_label")[modules]
    fig, ax = plt.subplots(figsize=(8, max(4, len(mat) * 0.35)))
    sns.heatmap(mat, annot=True, fmt=".2f", cmap="RdYlGn", center=0, ax=ax)
    ax.set_title("NPI modules: mouse glial timecourse vs rat 48 h pMCAO")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
