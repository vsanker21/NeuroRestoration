"""External GEO cohort validation of NPI (independent of integrative atlas)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import stats

from .cache_paths import cache_root
from .external_cohort import load_external_cohort, load_external_config
from .gene_symbols import resolve_genes_to_varnames
from .npi import load_gene_modules
from .npi_external_validation import module_gene_coverage
from .npi_validation import _mannwhitney_report, bootstrap_mean_diff, pseudobulk_table

ROOT = Path(__file__).resolve().parents[1]
DISCOVERY_ATLAS = ROOT / "results" / "mouse_atlas" / "mouse_integrated_atlas.h5ad"


def _pseudobulk_contrast(
    pb: pd.DataFrame,
    mask_sham: pd.Series,
    mask_stroke: pd.Series,
    label: str,
) -> dict[str, Any]:
    rep = _mannwhitney_report(
        pb.loc[mask_sham, "mean_npi"].to_numpy(),
        pb.loc[mask_stroke, "mean_npi"].to_numpy(),
    )
    rep.update(
        bootstrap_mean_diff(
            pb.loc[mask_sham, "mean_npi"].to_numpy(),
            pb.loc[mask_stroke, "mean_npi"].to_numpy(),
        )
    )
    rep["contrast"] = label
    return rep


def _discovery_reference_profile() -> pd.DataFrame:
    """Mean NPI by cell type x condition from discovery atlas (not external)."""
    ad = sc.read_h5ad(DISCOVERY_ATLAS)
    if "NPI" not in ad.obs.columns:
        from .npi import compute_npi

        ad = compute_npi(ad)
    ad = ad[ad.obs["dataset"].isin(["GSE174574", "GSE233813"])].copy()
    tab = (
        ad.obs.groupby(["cell_type_major", "condition"], observed=True)["NPI"]
        .mean()
        .reset_index(name="mean_npi_discovery")
    )
    return tab


def run_external_geo_validation(
    cohort_id: str = "GSE171393",
    out_dir: Path | None = None,
) -> dict[str, Any]:
    out_dir = out_dir or cache_root() / "external_cohort"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_external_config()
    cohort_meta = next(c for c in cfg["cohorts"] if c["id"] == cohort_id)

    adata = load_external_cohort(cohort_id)
    adata.write_h5ad(out_dir / f"{cohort_id}_npi_scored.h5ad")

    coverage = module_gene_coverage(adata)
    pb = pseudobulk_table(
        adata,
        ["dataset", "sample_id", "condition", "cell_type_major", "stroke_model", "tissue"],
    )
    pb.to_csv(out_dir / f"{cohort_id}_pseudobulk_npi.csv", index=False)

    tests: list[dict[str, Any]] = []
    sham = pb["condition"] == "sham"
    stroke = pb["condition"] == "stroke"

    tests.append(_pseudobulk_contrast(pb, sham, stroke, f"{cohort_id}_all_cells_sham_vs_stroke"))

    for ct in ("opc", "oligodendrocyte", "microglia", "endothelial", "astrocyte"):
        sub = pb["cell_type_major"] == ct
        if sham[sub].sum() >= 2 and stroke[sub].sum() >= 2:
            tests.append(
                _pseudobulk_contrast(
                    pb,
                    sham & sub,
                    stroke & sub,
                    f"{cohort_id}_{ct}_sham_vs_stroke",
                )
            )

    oligo_lineage = pb["cell_type_major"].isin(["opc", "oligodendrocyte"])
    if sham[oligo_lineage].sum() >= 2 and stroke[oligo_lineage].sum() >= 2:
        h1 = _pseudobulk_contrast(
            pb,
            sham & oligo_lineage,
            stroke & oligo_lineage,
            f"{cohort_id}_oligo_lineage_sham_vs_stroke",
        )
    else:
        h1 = {"error": "insufficient pseudobulk samples for oligo lineage"}

    remy_ext = coverage["modules"].get("remyelination", {})
    remy_frac_ext = remy_ext.get("fraction", 0)
    h2 = {
        "remyelination_fraction_external": remy_frac_ext,
        "remyelination_n_genes_external": remy_ext.get("n_present"),
        "remyelination_genes_external": remy_ext.get("genes_present"),
        "pass": remy_frac_ext >= 0.15,
        "note": "External cohort should detect more remyelination module genes than 3-gene HVG subset.",
    }

    # H3 sign concordance remyelination module vs NPI in oligo lineage cells
    ol_cells = adata.obs["cell_type_major"].isin(["opc", "oligodendrocyte"])
    sub_cells = adata[ol_cells]
    h3: dict[str, Any] = {}
    if sub_cells.n_obs > 50 and "npi_remyelination" in sub_cells.obs.columns:
        sham_m = sub_cells[sub_cells.obs["condition"] == "sham"]
        stroke_m = sub_cells[sub_cells.obs["condition"] == "stroke"]
        if sham_m.n_obs > 10 and stroke_m.n_obs > 10:
            d_npi = float(stroke_m.obs["NPI"].mean() - sham_m.obs["NPI"].mean())
            d_remy = float(stroke_m.obs["npi_remyelination"].mean() - sham_m.obs["npi_remyelination"].mean())
            h3 = {
                "delta_NPI_stroke_minus_sham": d_npi,
                "delta_remyelination_module": d_remy,
                "signs_concordant": bool((d_npi == 0) or (np.sign(d_npi) == np.sign(d_remy))),
            }

    # H4 discovery profile correlation
    ext_prof = (
        adata.obs.groupby(["cell_type_major", "condition"], observed=True)["NPI"]
        .mean()
        .reset_index(name="mean_npi_external")
    )
    disc = _discovery_reference_profile()
    merged = ext_prof.merge(disc, on=["cell_type_major", "condition"], how="inner")
    if len(merged) >= 4:
        r, p = stats.spearmanr(merged["mean_npi_external"], merged["mean_npi_discovery"])
        h4 = {
            "n_strata": int(len(merged)),
            "spearman_r": float(r),
            "p_value": float(p),
            "table": merged.to_dict(orient="records"),
        }
    else:
        h4 = {"error": "too few shared strata", "n_strata": int(len(merged))}

    hypotheses = {
        "H1_oligo_lineage_sham_vs_stroke": h1,
        "H2_module_coverage": h2,
        "H3_sign_concordance": h3,
        "H4_discovery_correlation": h4,
    }
    for h in cfg.get("preregistered_hypotheses", []):
        hid = h["id"]
        if hid == "H1" and isinstance(h1, dict):
            h1["hypothesis_supported"] = bool(h1.get("p_value", 1) < h.get("alpha", 0.05))
        if hid == "H2":
            h2["hypothesis_supported"] = bool(h2.get("pass", False))

    report: dict[str, Any] = {
        "cohort_id": cohort_id,
        "cohort_metadata": cohort_meta,
        "data_quality_note": (
            "GEO GSE171393 GSM5224824_M2 matrix was truncated in the archive; "
            "analysis uses GSM5224821_C1, GSM5224822_C2 (control), GSM5224823_M1 (2VO) only."
        ),
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "n_samples": int(adata.obs["sample_id"].nunique()),
        "module_coverage": coverage,
        "inferential_tests": tests,
        "preregistered_hypotheses": hypotheses,
        "rationale": (
            f"{cohort_id} was excluded from the integrative atlas (GSE174574, GSE233813, GSE225948). "
            f"It uses a distinct model ({cohort_meta.get('model')}) and tissue ({cohort_meta.get('tissue')}) "
            "to test whether NPI shifts generalize beyond the discovery cohorts."
        ),
    }

    # Cell-level test (supplementary; pseudobulk underpowered with n=3 libraries)
    sham_cells = adata.obs["condition"] == "sham"
    stroke_cells = adata.obs["condition"] == "stroke"
    cell_test = _mannwhitney_report(
        adata.obs.loc[sham_cells, "NPI"].to_numpy(),
        adata.obs.loc[stroke_cells, "NPI"].to_numpy(),
    )
    cell_test["contrast"] = f"{cohort_id}_cell_level_sham_vs_stroke"
    cell_test["note"] = "Exploratory; pseudobulk n=2 sham vs n=1 stroke libraries limits sample-level inference."
    tests.append(cell_test)

    pd.DataFrame(tests).to_csv(out_dir / f"{cohort_id}_external_tests.csv", index=False)
    (out_dir / f"{cohort_id}_external_validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report
