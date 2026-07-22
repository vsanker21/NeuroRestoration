"""Exploratory RI vs author-provided behavior (Phase 2 E1 / Phase 3)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]


def _pick_behavior_column(beh: pd.DataFrame, priority: list[str]) -> str | None:
    for col in priority:
        if col in beh.columns and beh[col].notna().sum() >= 3:
            return col
    for col in beh.columns:
        if "rotarod" in col.lower() and beh[col].notna().sum() >= 3:
            return col
    return None


def _spearman_with_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 3:
        return {"executed": False, "reason": f"insufficient n={len(x)}"}
    rho, p = stats.spearmanr(x, y)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), len(x))
        r, _ = stats.spearmanr(x[idx], y[idx])
        if np.isfinite(r):
            boots.append(r)
    ci = np.percentile(boots, [2.5, 97.5]).tolist() if boots else [float("nan"), float("nan")]
    return {
        "executed": True,
        "n": int(len(x)),
        "spearman_rho": float(rho),
        "p_value_two_sided": float(p),
        "rho_ci95_bootstrap": [float(ci[0]), float(ci[1])],
    }


def run_bulk_behavior_correlation(
    ri_scores_csv: Path,
    behavior_csv: Path,
    join_key: str = "gsm",
    behavior_priority: list[str] | None = None,
    out_dir: Path | None = None,
    cohort_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge bulk RI scores with author behavior table and run Spearman."""
    priority = behavior_priority or [
        "rotarod_d7_sec",
        "rotarod_d21_sec",
        "rotarod_d14_sec",
        "rotarod_latency_d7_sec",
    ]
    if not behavior_csv.exists():
        return {
            "executed": False,
            "reason": f"missing behavior file: {behavior_csv}",
            "template": str(behavior_csv.with_name(behavior_csv.stem.replace("_behavior", "_behavior_template") + ".csv")),
        }
    if not ri_scores_csv.exists():
        return {"executed": False, "reason": f"missing RI scores: {ri_scores_csv}"}

    ri = pd.read_csv(ri_scores_csv)
    beh = pd.read_csv(behavior_csv)
    if join_key not in ri.columns or join_key not in beh.columns:
        return {"executed": False, "reason": f"join_key {join_key} missing from RI or behavior table"}

    merged = ri.merge(beh, on=join_key, how="inner")
    bcol = _pick_behavior_column(beh, priority)
    if not bcol:
        return {"executed": False, "reason": "no behavior column with ≥3 non-null values"}

    test = _spearman_with_ci(merged["ri_bulk"].values, merged[bcol].values)
    report: dict[str, Any] = {
        "analysis_tier": "exploratory_author_linked_behavior",
        "ri_tier": "bulk",
        "behavior_column": bcol,
        "join_key": join_key,
        "n_merged": int(len(merged)),
        "correlation": test,
        "matches_preregistered_primary": False,
        "interpretation": (
            "Exploratory bulk RI vs author-provided behavior. "
            "Does NOT validate preregistered scRNA RI vs functional recovery primary."
        ),
        "cohort_meta": cohort_meta or {},
    }
    if cohort_meta:
        report["matches_preregistered_primary"] = bool(cohort_meta.get("matches_preregistered_primary", False))
        report["match_notes"] = cohort_meta.get("match_notes", "")

    out_dir = out_dir or (ROOT / "results" / "public_validation" / "linked_behavior")
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_dir / f"{behavior_csv.stem}_merged.csv", index=False)
    tag = cohort_meta.get("gse_id", "cohort") if cohort_meta else "cohort"
    out_json = out_dir / f"{tag}_behavior_correlation_report.json"
    out_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def run_scrna_behavior_correlation(
    adata_path: Path,
    behavior_csv: Path,
    sample_id_col: str = "scRNA_sample_id",
    behavior_join_col: str = "scRNA_sample_id",
    out_dir: Path | None = None,
    cohort_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Phase 3: locked scRNA RI vs author/GEO-linked behavior."""
    import scanpy as sc

    from .recovery_index import aggregate_animal_ri, compute_recovery_index, config_integrity_hash

    if not adata_path.exists():
        return {"executed": False, "reason": f"missing h5ad: {adata_path}"}
    if not behavior_csv.exists():
        return {"executed": False, "reason": f"missing behavior file: {behavior_csv}"}

    adata = sc.read_h5ad(adata_path)
    if "counts" in adata.layers:
        adata.X = adata.layers["counts"].copy()
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
    adata = compute_recovery_index(adata)
    ri = aggregate_animal_ri(adata)
    beh = pd.read_csv(behavior_csv)

    join_col = behavior_join_col if behavior_join_col in beh.columns else "gsm"
    if join_col not in beh.columns:
        return {"executed": False, "reason": f"behavior join column {join_col} not found"}

    ri = ri.rename(columns={"sample_id": join_col})
    merged = ri.merge(beh, on=join_col, how="inner")
    stroke = merged[merged.get("condition", pd.Series(["stroke"] * len(merged))).astype(str).str.lower() == "stroke"]
    if stroke.sum() >= 3:
        merged = stroke

    bcol = _pick_behavior_column(beh, ["composite_recovery_score", "rotarod_d7_sec", "rotarod_latency_d7_sec"])
    if not bcol:
        return {"executed": False, "reason": "no suitable behavior column"}

    test = _spearman_with_ci(merged["ri_primary"].values, merged[bcol].values)
    report: dict[str, Any] = {
        "analysis_tier": "exploratory_linked_scrna_behavior",
        "integrity_hash": config_integrity_hash(),
        "ri_tier": "scrna",
        "behavior_column": bcol,
        "n_merged": int(len(merged)),
        "correlation": test,
        "matches_preregistered_primary": bool(cohort_meta.get("matches_preregistered_primary", False)) if cohort_meta else False,
        "match_notes": (cohort_meta or {}).get("match_notes", "Amended exploratory cohort unless model/time match MCAO d5-10"),
        "interpretation": (
            "Exploratory scRNA RI vs linked behavior. "
            "Original OSF primary requires MCAO d5-10 scRNA + blinded rotarod/mNSS."
        ),
        "cohort_meta": cohort_meta or {},
    }
    out_dir = out_dir or (ROOT / "results" / "public_validation" / "linked_behavior")
    out_dir.mkdir(parents=True, exist_ok=True)
    gse = (cohort_meta or {}).get("gse_id", "scrna_cohort")
    merged.to_csv(out_dir / f"{gse}_scrna_behavior_merged.csv", index=False)
    (out_dir / f"{gse}_scrna_behavior_correlation_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    return report
