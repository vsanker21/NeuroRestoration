"""Prospective cohort: composite recovery score + preregistered primary endpoint."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .recovery_index import (
    aggregate_animal_ri,
    config_integrity_hash,
    load_recovery_index_config,
)

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_INTEGRITY_HASH = "70075a674c04889609465b807aab9f5110198f224524bb3f2ca07bff4f5b0925"
LOCK_RECORD = ROOT / "preregistration" / "LOCK_RECORD.json"

BEHAVIOR_REQUIRED = [
    "animal_id",
    "condition",
    "rotarod_latency_d7_sec",
    "mnss_d0",
    "mnss_d7",
]
BEHAVIOR_OPTIONAL = ["cylinder_asymmetry_d7", "scRNA_sample_id", "molecular_timepoint_days"]


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj) if isinstance(obj, np.floating) else int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(x) for x in obj]
    return obj


def load_lock_record() -> dict[str, Any]:
    if not LOCK_RECORD.exists():
        return {"osf_registered": False, "warning": "LOCK_RECORD.json missing — register OSF before behavior readout"}
    return json.loads(LOCK_RECORD.read_text(encoding="utf-8"))


def assert_preregistered_lock(strict: bool = True) -> dict[str, Any]:
    """
  Fail closed if locked RI definition changed or OSF not recorded (when strict).

  strict=False: warn only (for dry-run / CI).
  """
    cfg = load_recovery_index_config()
    h = config_integrity_hash(cfg)
    record = load_lock_record()
    issues: list[str] = []
    if h != EXPECTED_INTEGRITY_HASH:
        issues.append(f"integrity_hash mismatch: got {h}, expected {EXPECTED_INTEGRITY_HASH}")
    url = str(record.get("osf_url") or "")
    placeholder = not url or "pending-replace" in url.lower()
    if strict and not record.get("osf_registered"):
        issues.append(
            "OSF preregistration not recorded in preregistration/LOCK_RECORD.json "
            "(run scripts/set_osf_registration_url.py after OSF submit)"
        )
    if strict and record.get("osf_registered") and placeholder:
        issues.append("osf_url is still a placeholder — paste your OSF registration link from the OSF dashboard")
    if record.get("integrity_hash_at_registration") and record["integrity_hash_at_registration"] != h:
        issues.append("config changed after OSF registration")
    if issues:
        raise RuntimeError("Preregistration lock check failed:\n  - " + "\n  - ".join(issues))
    status = record.get("osf_publication_status", "unknown")
    return {
        "integrity_hash": h,
        "lock_record": record,
        "osf_publication_status": status,
        "pending_admin_review": status == "pending_admin_review",
    }


def compute_sham_rotarod_baseline(behavior: pd.DataFrame) -> float:
    sham = behavior[behavior["condition"].astype(str).str.lower() == "sham"]
    if sham.empty:
        raise ValueError("Need sham animals to define rotarod baseline (median latency d7)")
    col = "rotarod_latency_d7_sec"
    if col not in sham.columns or sham[col].isna().all():
        raise ValueError(f"Sham rotarod column missing or all NA: {col}")
    return float(sham[col].median())


def compute_composite_recovery_score(
    behavior: pd.DataFrame,
    sham_rotarod_baseline: float | None = None,
) -> pd.DataFrame:
    """
    Preregistered composite (stroke animals for primary correlation).

    z-scored across stroke animals:
      (1) rotarod_d7 / sham_baseline
      (2) mnss_d0 - mnss_d7  (improvement)
      (3) -cylinder_asymmetry_d7 if present
    Mean of available assays; minimum 2 required per animal.
    """
    cfg = load_recovery_index_config()
    min_assays = int(cfg["primary_analysis"]["recovery_covariate"]["minimum_assays"])
    df = behavior.copy()
    df["condition"] = df["condition"].astype(str).str.lower()
    if sham_rotarod_baseline is None:
        sham_rotarod_baseline = compute_sham_rotarod_baseline(df)

    stroke = df[df["condition"] == "stroke"].copy()
    if stroke.empty:
        raise ValueError("No stroke animals in behavior table")

    stroke["rotarod_ratio"] = stroke["rotarod_latency_d7_sec"] / sham_rotarod_baseline
    stroke["mnss_improvement"] = stroke["mnss_d0"] - stroke["mnss_d7"]

    z_cols: list[str] = []
    for raw, zname in [
        ("rotarod_ratio", "z_rotarod"),
        ("mnss_improvement", "z_mnss"),
    ]:
        v = stroke[raw].astype(float)
        if v.notna().sum() < 3:
            stroke[zname] = np.nan
        else:
            stroke[zname] = (v - v.mean()) / v.std(ddof=1) if v.std(ddof=1) > 0 else 0.0
        z_cols.append(zname)

    if "cylinder_asymmetry_d7" in stroke.columns and stroke["cylinder_asymmetry_d7"].notna().any():
        v = -stroke["cylinder_asymmetry_d7"].astype(float)
        stroke["z_cylinder"] = (v - v.mean()) / v.std(ddof=1) if v.std(ddof=1) > 0 else 0.0
        z_cols.append("z_cylinder")
    else:
        stroke["z_cylinder"] = np.nan

    def _row_composite(row: pd.Series) -> float:
        parts = [row[c] for c in z_cols if c in row.index and pd.notna(row[c])]
        if len(parts) < min_assays:
            return np.nan
        return float(np.mean(parts))

    stroke["composite_recovery_score"] = stroke.apply(_row_composite, axis=1)
    stroke["sham_rotarod_baseline_used"] = sham_rotarod_baseline
    return stroke


def run_primary_spearman(
    merged: pd.DataFrame,
    ri_col: str = "ri_primary",
    recovery_col: str = "composite_recovery_score",
) -> dict[str, Any]:
    """Single pre-specified primary test: Spearman RI vs composite recovery (stroke only)."""
    cfg = load_recovery_index_config()
    test_cfg = cfg["primary_analysis"]["statistical_test"]
    alpha = float(test_cfg["alpha"])
    sub = merged[merged["condition"].astype(str).str.lower() == "stroke"].copy()
    m = sub[ri_col].notna() & sub[recovery_col].notna()
    n = int(m.sum())
    if n < 8:
        return {
            "primary_test_executed": False,
            "reason": f"insufficient paired stroke animals (n={n}, need >=8 for pre-specified analysis)",
            "n_paired": n,
        }
    x = sub.loc[m, ri_col].astype(float)
    y = sub.loc[m, recovery_col].astype(float)
    rho, p_two = stats.spearmanr(x, y)
    # Bootstrap CI for rho
    rng = np.random.default_rng(42)
    boots: list[float] = []
    idx = np.arange(n)
    for _ in range(2000):
        pick = rng.choice(idx, size=n, replace=True)
        r, _ = stats.spearmanr(x.iloc[pick], y.iloc[pick])
        boots.append(float(r))
    ci_low, ci_high = np.percentile(boots, [2.5, 97.5])
    reject = bool(p_two < alpha and rho > 0)
    return _json_safe(
        {
            "primary_test_executed": True,
            "test": "spearman_correlation",
            "hypothesis": "H1: rho > 0 (stroke animals, continuous recovery)",
            "alpha": alpha,
            "two_sided": test_cfg.get("two_sided", True),
            "n_paired": n,
            "spearman_rho": float(rho),
            "p_value_two_sided": float(p_two),
            "rho_ci95_bootstrap": [float(ci_low), float(ci_high)],
            "reject_h0_at_alpha": reject,
            "interpretation": (
                "Supports preregistered H1 if reject_h0_at_alpha and rho>0"
                if reject
                else "Does not reject H0 at alpha (or rho<=0)"
            ),
        }
    )


def merge_ri_behavior(
    animal_ri: pd.DataFrame,
    behavior_scored: pd.DataFrame,
    animal_id_col: str = "animal_id",
) -> pd.DataFrame:
    """Merge per-animal RI with behavior (match on animal_id or scRNA_sample_id)."""
    ri = animal_ri.copy()
    beh = behavior_scored.copy()
    if "scRNA_sample_id" in beh.columns and beh["scRNA_sample_id"].notna().any():
        ri_key = "sample_id" if "sample_id" in ri.columns else "animal_id"
        merged = beh.merge(
            ri,
            left_on="scRNA_sample_id",
            right_on=ri_key,
            how="inner",
            suffixes=("", "_ri"),
        )
    else:
        merged = beh.merge(ri, on=animal_id_col, how="inner", suffixes=("", "_ri"))
    return merged


def build_primary_report(
    primary_result: dict[str, Any],
    merged: pd.DataFrame,
    integrity_hash: str,
    lock_record: dict[str, Any],
    paths: dict[str, str] | None = None,
) -> dict[str, Any]:
    return _json_safe(
        {
            "analysis_id": "PRIMARY_RI_vs_composite_recovery",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "integrity_hash": integrity_hash,
            "osf_url": lock_record.get("osf_url"),
            "osf_registered": lock_record.get("osf_registered", False),
            "forbidden": load_recovery_index_config().get("forbidden_after_lock"),
            "n_stroke_in_analysis": int(
                merged[merged["condition"].astype(str).str.lower() == "stroke"].shape[0]
            ),
            "primary_endpoint": primary_result,
            "data_paths": paths or {},
            "note": "Computed with recovery_index.py only; NPI not used.",
        }
    )
