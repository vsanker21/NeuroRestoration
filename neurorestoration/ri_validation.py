"""Recovery Index (RI) robustness: coverage, null modules, LOO cell types, RI vs NPI."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from scipy import stats

from .npi import compute_npi
from .recovery_index import (
    aggregate_animal_ri,
    compute_recovery_index,
    load_recovery_index_config,
)

ROOT = Path(__file__).resolve().parents[1]


def _prep_counts_log(adata: AnnData) -> AnnData:
    ad = adata.copy()
    if "counts" in ad.layers:
        ad.X = ad.layers["counts"].copy()
    elif float(ad.X.max()) > 50:
        pass
    else:
        return ad
    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)
    return ad


def module_coverage_ri(adata: AnnData) -> dict[str, Any]:
    cfg = load_recovery_index_config()
    report: dict[str, Any] = {"n_var": int(adata.n_vars), "modules": {}}
    for name, genes in cfg["modules"].items():
        present = [g for g in genes if g in adata.var_names]
        report["modules"][name] = {
            "n_present": len(present),
            "n_total": len(genes),
            "fraction": len(present) / len(genes) if genes else 0.0,
            "genes_present": present,
            "genes_missing": [g for g in genes if g not in adata.var_names],
        }
    return report


def coverage_by_cohort(adata: AnnData) -> list[dict[str, Any]]:
    rows = []
    if "dataset" not in adata.obs.columns:
        rows.append({"dataset": "all", **module_coverage_ri(adata)})
        return rows
    for ds in sorted(adata.obs["dataset"].unique()):
        sub = adata[adata.obs["dataset"] == ds]
        cov = module_coverage_ri(sub)
        rows.append({"dataset": str(ds), "n_var": cov["n_var"], "modules": cov["modules"]})
    return rows


def null_random_modules_ri(
    adata: AnnData,
    n_iter: int = 100,
    seed: int = 42,
    dataset_filter: str | None = "GSE233813",
) -> dict[str, Any]:
    """Null RI modules: random gene sets matched in size; Spearman vs calendar time."""
    cfg = load_recovery_index_config()
    rng = np.random.default_rng(seed)
    ad = _prep_counts_log(adata)
    sub = ad[ad.obs["dataset"] == dataset_filter].copy() if dataset_filter and "dataset" in ad.obs.columns else ad
    if sub.n_obs < 200:
        return {"error": "insufficient cells", "dataset_filter": dataset_filter}

    time = pd.to_numeric(sub.obs["time_days"], errors="coerce")
    valid = time.notna() & (sub.obs["condition"] == "stroke")
    if valid.sum() < 100:
        valid = time.notna()
    time_v = time[valid].to_numpy()
    expressed = sub.var_names.astype(str).tolist()

    results: dict[str, Any] = {"dataset_filter": dataset_filter, "n_iter": n_iter, "modules": {}}
    for mod_name, genes in cfg["modules"].items():
        use = [g for g in genes if g in sub.var_names]
        n_genes = len(use)
        if n_genes < 3:
            continue
        key = f"_ri_nulltest_{mod_name}"
        sc.tl.score_genes(sub, gene_list=use, score_name=key, use_raw=False)
        real_r, _ = stats.spearmanr(sub.obs.loc[valid, key], time_v)

        null_rs = []
        for _ in range(n_iter):
            pick = rng.choice(expressed, size=n_genes, replace=False).tolist()
            sc.tl.score_genes(sub, gene_list=pick, score_name="_null", use_raw=False)
            r, _ = stats.spearmanr(sub.obs.loc[valid, "_null"], time_v)
            if np.isfinite(r):
                null_rs.append(float(r))
        null_rs = np.array(null_rs)
        results["modules"][mod_name] = {
            "n_genes": n_genes,
            "real_spearman_vs_time": float(real_r) if np.isfinite(real_r) else None,
            "null_mean": float(np.mean(null_rs)) if len(null_rs) else None,
            "null_std": float(np.std(null_rs)) if len(null_rs) else None,
            "null_95th_percentile": float(np.percentile(null_rs, 95)) if len(null_rs) else None,
            "permutation_p_exceed_null": float(np.mean(null_rs >= real_r)) if len(null_rs) and np.isfinite(real_r) else None,
            "real_exceeds_null_95pct": bool(len(null_rs) and np.isfinite(real_r) and real_r > np.percentile(null_rs, 95)),
            "note": "Calendar time is not functional recovery",
        }
    return results


def leave_one_cell_type_out(adata: AnnData) -> list[dict[str, Any]]:
    """Primary RI aggregation with each preregistered cell type dropped."""
    cfg = load_recovery_index_config()
    included = list(cfg["primary_analysis"]["ri_aggregation"]["cell_types_included"])
    ad = compute_recovery_index(_prep_counts_log(adata))
    full = aggregate_animal_ri(ad)
    rows: list[dict[str, Any]] = []
    for drop in included:
        keep = [c for c in included if c != drop]
        partial = aggregate_animal_ri(ad, included_cell_types=keep)
        merged = full.merge(partial, on="sample_id", suffixes=("_full", "_loo"))
        r, p = stats.spearmanr(merged["ri_primary_full"], merged["ri_primary_loo"])
        rows.append(
            {
                "dropped_cell_type": drop,
                "n_cell_types_remaining": len(keep),
                "spearman_vs_full_ri": float(r) if np.isfinite(r) else None,
                "p_value": float(p) if np.isfinite(p) else None,
                "mean_abs_delta": float(np.mean(np.abs(merged["ri_primary_full"] - merged["ri_primary_loo"]))),
            }
        )
    return rows


def ri_vs_npi_library_correlation(adata: AnnData) -> dict[str, Any]:
    """Library-level Spearman between RI (locked) and exploratory NPI."""
    ad = _prep_counts_log(adata)
    ad = compute_npi(ad)
    ad = compute_recovery_index(ad)
    ri = aggregate_animal_ri(ad)
    npi_pb = (
        ad.obs.groupby("sample_id", observed=True)["NPI"]
        .mean()
        .reset_index()
        .rename(columns={"NPI": "mean_npi"})
    )
    merged = ri.merge(npi_pb, on="sample_id")
    merged = merged[merged["ri_primary"].notna() & merged["mean_npi"].notna()]
    if len(merged) < 4:
        return {"error": "insufficient libraries", "n": int(len(merged))}
    r, p = stats.spearmanr(merged["ri_primary"], merged["mean_npi"])
    by_ds = {}
    if "dataset" in merged.columns:
        for ds in merged["dataset"].unique():
            m = merged[merged["dataset"] == ds]
            if len(m) >= 4:
                rr, pp = stats.spearmanr(m["ri_primary"], m["mean_npi"])
                by_ds[str(ds)] = {"n": int(len(m)), "spearman_rho": float(rr), "p_value": float(pp)}
    return {
        "n_libraries": int(len(merged)),
        "spearman_ri_vs_npi": float(r),
        "p_value": float(p),
        "by_dataset": by_ds,
        "note": "RI and NPI use distinct locked gene sets; correlation is descriptive only",
    }


def ri_dataset_confound_check(adata: AnnData) -> dict[str, Any]:
    """RI vs dataset indicator (stroke libraries) — flags batch confounding."""
    ad = compute_recovery_index(_prep_counts_log(adata))
    ri = aggregate_animal_ri(ad)
    meta = adata.obs.drop_duplicates("sample_id").set_index("sample_id")
    for col in ("time_days", "condition", "dataset"):
        if col in meta.columns:
            ri[col] = meta.loc[ri["sample_id"], col].values
    stroke = ri[ri["condition"] == "stroke"].copy()
    stroke["time_days"] = pd.to_numeric(stroke["time_days"], errors="coerce")
    out: dict[str, Any] = {}
    m = stroke["time_days"].notna() & stroke["ri_primary"].notna()
    if m.sum() >= 4:
        r, p = stats.spearmanr(stroke.loc[m, "ri_primary"], stroke.loc[m, "time_days"])
        out["stroke_ri_vs_time"] = {"n": int(m.sum()), "spearman_rho": float(r), "p_value": float(p)}
    if "dataset" in stroke.columns and stroke["dataset"].nunique() >= 2:
        ds_codes = pd.Categorical(stroke["dataset"]).codes
        r2, p2 = stats.spearmanr(stroke["ri_primary"], ds_codes)
        out["stroke_ri_vs_dataset_code"] = {
            "n": int(len(stroke)),
            "spearman_rho": float(r2),
            "p_value": float(p2),
            "warning": "Dataset confounding possible if significant",
        }
    return out


def run_full_ri_validation(atlas_path: Path, out_dir: Path, *, n_null_iter: int = 100) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    adata = sc.read_h5ad(atlas_path)
    from .recovery_index import config_integrity_hash

    cfg = load_recovery_index_config()
    report: dict[str, Any] = {
        "atlas_path": str(atlas_path),
        "integrity_hash": config_integrity_hash(cfg),
    }

    cov_all = module_coverage_ri(adata)
    report["module_coverage_atlas"] = cov_all
    report["module_coverage_by_cohort"] = coverage_by_cohort(adata)

    report["null_random_modules"] = null_random_modules_ri(adata, n_iter=n_null_iter)
    report["leave_one_cell_type_out"] = leave_one_cell_type_out(adata)
    report["ri_vs_npi"] = ri_vs_npi_library_correlation(adata)
    report["confound_checks"] = ri_dataset_confound_check(adata)

    from .cache_paths import cache_root

    ext_h5 = cache_root() / "external_cohort" / "GSE171393_npi_scored.h5ad"
    if ext_h5.exists():
        ext = sc.read_h5ad(ext_h5)
        if "RI" not in ext.obs.columns:
            ext = compute_recovery_index(_prep_counts_log(ext))
        report["module_coverage_GSE171393"] = module_coverage_ri(ext)

    text = json.dumps(report, indent=2, default=str)
    (out_dir / "ri_validation_report.json").write_text(text, encoding="utf-8")

    # CSV exports
    loo_df = pd.DataFrame(report["leave_one_cell_type_out"])
    loo_df.to_csv(out_dir / "ri_leave_one_cell_type.csv", index=False)
    if report.get("ri_vs_npi") and "spearman_ri_vs_npi" in report["ri_vs_npi"]:
        pd.DataFrame([report["ri_vs_npi"]]).to_csv(out_dir / "ri_vs_npi_summary.csv", index=False)
        _plot_ri_vs_npi(atlas_path, out_dir)

    return report


def _plot_ri_vs_npi(atlas_path: Path, out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    adata = sc.read_h5ad(atlas_path)
    ad = _prep_counts_log(adata)
    ad = compute_npi(ad)
    ad = compute_recovery_index(ad)
    ri = aggregate_animal_ri(ad)
    npi_pb = ad.obs.groupby("sample_id", observed=True)["NPI"].mean().reset_index().rename(columns={"NPI": "mean_npi"})
    merged = ri.merge(npi_pb, on="sample_id")
    merged = merged[merged["ri_primary"].notna() & merged["mean_npi"].notna()]
    if len(merged) < 3:
        return
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(merged["mean_npi"], merged["ri_primary"], s=60, edgecolors="k")
    r, p = stats.spearmanr(merged["ri_primary"], merged["mean_npi"])
    ax.set_xlabel("Mean NPI (library)")
    ax.set_ylabel("Recovery Index (library)")
    ax.set_title(f"RI vs NPI (n={len(merged)} libraries)\nSpearman ρ={r:.2f}, p={p:.2f}")
    fig.tight_layout()
    fig.savefig(out_dir / "ri_vs_npi_scatter.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
