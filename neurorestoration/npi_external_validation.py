"""External NPI validation: full-gene scoring, HVG concordance, leave-one-dataset-out."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from scipy import stats

from .annotate import annotate_sample
from .cache_paths import cache_root, fullgene_atlas_cache
from .integrate import concat_atlas
from .loaders import load_all_mouse_samples
from .npi import compute_npi, load_gene_modules
from .npi_validation import _mannwhitney_report, bootstrap_mean_diff, pseudobulk_table
from .qc import preprocess_sample

ROOT = Path(__file__).resolve().parents[1]

# GSE225948: young/aged immune–vascular; no MCAO stroke time course — held out from stroke-temporal claims
HELD_OUT_STROKE_TEMPORAL = "GSE225948"
# GSE174574: independent vascular/immune stroke cohort for replication of EC contrast
HELD_OUT_EC_REPLICATION = "GSE174574"


def build_fullgene_atlas(
    cache_path: Path | None = None,
    *,
    force_rebuild: bool = False,
    write_cache: bool = False,
) -> AnnData:
    """
    Concatenate QC'd samples on all shared genes (no HVG reduction) and score NPI.

    By default does not write a large h5ad (avoids disk exhaustion); only summary CSVs
    are persisted by run_external_validation().
    """
    cache_path = cache_path or fullgene_atlas_cache()
    if write_cache and cache_path.exists() and not force_rebuild:
        return sc.read_h5ad(cache_path)

    adatas = []
    for ad in load_all_mouse_samples():
        ad = preprocess_sample(ad)
        ad = annotate_sample(ad)
        adatas.append(ad)
    adata = concat_atlas(adatas)
    adata.var_names_make_unique()
    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata = compute_npi(adata)
    if write_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        adata.write_h5ad(cache_path)
    return adata


def module_gene_coverage(adata: AnnData) -> dict[str, Any]:
    cfg = load_gene_modules()
    report: dict[str, Any] = {"n_var": int(adata.n_vars), "modules": {}}
    for name, genes in cfg["modules"].items():
        present = [g for g in genes if g in adata.var_names]
        report["modules"][name] = {
            "n_present": len(present),
            "n_total": len(genes),
            "fraction": len(present) / len(genes) if genes else 0.0,
            "genes_present": present,
        }
    return report


def compare_hvg_vs_fullgene(
    hvg_path: Path,
    full: AnnData,
    *,
    max_cells: int = 50_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Correlate per-cell and pseudobulk NPI between integrated HVG atlas and full-gene atlas."""
    hvg = sc.read_h5ad(hvg_path)
    if "NPI" not in hvg.obs.columns:
        hvg = compute_npi(hvg)

    # Align on cell barcodes (atlas_index unique obs names from concat)
    common = hvg.obs_names.intersection(full.obs_names)
    if len(common) < 1000:
        return {"error": f"too few overlapping cells ({len(common)})"}

    if len(common) > max_cells:
        rng = np.random.default_rng(seed)
        common = pd.Index(rng.choice(common.to_numpy(), size=max_cells, replace=False))

    a = hvg[common].obs["NPI"].astype(float)
    b = full[common].obs["NPI"].astype(float)
    r_cell, p_cell = stats.spearmanr(a, b)

    pb_h = pseudobulk_table(hvg[common], ["dataset", "sample_id", "condition", "cell_type_major"])
    pb_f = pseudobulk_table(full[common], ["dataset", "sample_id", "condition", "cell_type_major"])
    merged = pb_h.merge(
        pb_f,
        on=["sample_id", "dataset", "condition", "cell_type_major"],
        suffixes=("_hvg", "_full"),
    )
    r_pb, p_pb = stats.spearmanr(merged["mean_npi_hvg"], merged["mean_npi_full"])

    return {
        "n_cells_compared": int(len(common)),
        "cell_spearman_r": float(r_cell),
        "cell_spearman_p": float(p_cell),
        "n_pseudobulk_pairs": int(len(merged)),
        "pseudobulk_spearman_r": float(r_pb),
        "pseudobulk_spearman_p": float(p_pb),
        "interpretation": (
            "High concordance indicates HVG restriction does not dominate NPI ranking; "
            "low concordance would imply the integrated atlas NPI is not reproducible on full genes."
        ),
    }


def _pseudobulk_contrast_pb(
    pb: pd.DataFrame,
    mask_a: pd.Series,
    mask_b: pd.Series,
    contrast_name: str,
    dataset: str,
) -> dict[str, Any]:
    rep = _mannwhitney_report(pb.loc[mask_a, "mean_npi"].to_numpy(), pb.loc[mask_b, "mean_npi"].to_numpy())
    rep.update(bootstrap_mean_diff(pb.loc[mask_a, "mean_npi"].to_numpy(), pb.loc[mask_b, "mean_npi"].to_numpy()))
    rep["contrast"] = contrast_name
    rep["dataset"] = dataset
    rep["scoring"] = "full_gene"
    rep["n_a"] = int(mask_a.sum())
    rep["n_b"] = int(mask_b.sum())
    return rep


def lodo_and_heldout_tests(full: AnnData) -> dict[str, Any]:
    """Pre-specified contrasts on full-gene NPI, including held-out cohort checks."""
    tests: list[dict[str, Any]] = []
    pb = pseudobulk_table(
        full, ["dataset", "sample_id", "condition", "age_group", "time_days", "cell_type_major"]
    )
    pb["time_days"] = pd.to_numeric(pb["time_days"], errors="coerce")

    tests.append(
        _pseudobulk_contrast_pb(
            pb,
            (pb["dataset"] == "GSE233813")
            & (pb["age_group"] == "adult")
            & (pb["condition"] == "sham"),
            (pb["dataset"] == "GSE233813")
            & (pb["age_group"] == "adult")
            & (pb["time_days"] == 7),
            "fullgene_GSE233813_adult_sham_vs_stroke_d7",
            "GSE233813",
        )
    )

    tests.append(
        _pseudobulk_contrast_pb(
            pb,
            (pb["dataset"] == "GSE174574")
            & (pb["cell_type_major"] == "endothelial")
            & (pb["condition"] == "sham"),
            (pb["dataset"] == "GSE174574")
            & (pb["cell_type_major"] == "endothelial")
            & (pb["condition"] == "stroke"),
            "fullgene_HELDOUT_GSE174574_EC_sham_vs_stroke",
            "GSE174574",
        )
    )

    tests.append(
        _pseudobulk_contrast_pb(
            pb,
            (pb["dataset"] == "GSE225948")
            & (pb["cell_type_major"] == "endothelial")
            & (pb["age_group"] == "young"),
            (pb["dataset"] == "GSE225948")
            & (pb["cell_type_major"] == "endothelial")
            & (pb["age_group"] == "aged"),
            "fullgene_HELDOUT_GSE225948_EC_young_vs_aged",
            "GSE225948",
        )
    )

    return {
        "held_out_stroke_temporal_dataset": HELD_OUT_STROKE_TEMPORAL,
        "held_out_ec_replication_dataset": HELD_OUT_EC_REPLICATION,
        "tests": tests,
        "note": (
            "GSE225948 is excluded from stroke-day temporal inference (no MCAO series). "
            "GSE174574 EC sham vs stroke is treated as an independent replication cohort scored on full genes."
        ),
    }


def cross_species_hypothesis_test(cs_path: Path) -> dict[str, Any]:
    """Formal pre-specified test with explicit accept/reject for translational module conservation."""
    from .npi_validation import cross_species_concordance

    base = cross_species_concordance(cs_path)
    prim = base.get("primary_module_profile", {})
    perm_p = prim.get("permutation_p_vs_random_pairs", np.nan)
    spearman_p = prim.get("spearman_p", np.nan)
    npi_diff = base.get("NPI_absolute_difference", np.nan)

    # Pre-specified: conservation supported only if permutation p<0.05 AND profile spearman p<0.05
    supported = bool(
        np.isfinite(perm_p)
        and np.isfinite(spearman_p)
        and perm_p < 0.05
        and spearman_p < 0.05
    )
    base["hypothesis"] = (
        "Mouse stroke d7 and rat severe stroke share a conserved four-module profile "
        "(beyond chance pairing of group means)."
    )
    base["hypothesis_supported"] = supported
    base["conclusion"] = (
        "Supported: module profiles are concordant beyond random group pairing."
        if supported
        else (
            "Rejected: numeric NPI similarity (Δ="
            f"{npi_diff:.3f}) is not accompanied by significant module-profile concordance "
            f"(Spearman P={spearman_p:.2f}, permutation P={perm_p:.2f}). "
            "Cross-species translational claims are not justified by these data."
        )
    )
    return base


def run_external_validation(
    hvg_atlas_path: Path | None = None,
    out_dir: Path | None = None,
    *,
    force_rebuild_full: bool = False,
) -> dict[str, Any]:
    out_dir = out_dir or cache_root()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    hvg_path = hvg_atlas_path or ROOT / "results" / "mouse_atlas" / "mouse_integrated_atlas.h5ad"

    full = build_fullgene_atlas(force_rebuild=force_rebuild_full)
    report: dict[str, Any] = {
        "module_coverage_full_gene": module_gene_coverage(full),
        "hvg_vs_fullgene": compare_hvg_vs_fullgene(hvg_path, full),
        "lodo_heldout": lodo_and_heldout_tests(full),
    }

    cs_path = ROOT / "results" / "cross_species" / "cross_species_module_scores.csv"
    if cs_path.exists():
        report["cross_species_hypothesis"] = cross_species_hypothesis_test(cs_path)

    pd.DataFrame(report["lodo_heldout"]["tests"]).to_csv(out_dir / "npi_external_validation_tests.csv", index=False)
    (out_dir / "npi_external_validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
