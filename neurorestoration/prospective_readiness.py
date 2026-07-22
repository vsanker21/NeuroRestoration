"""Enrollment and QC readiness checks for prospective RI validation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .cache_paths import prospective_cohort_dir

ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict[str, Any]:
    return json.loads((ROOT / "config" / "prospective_cohort.json").read_text(encoding="utf-8"))


def check_cohort_readiness(root: Path | None = None) -> dict[str, Any]:
    root = root or ROOT
    cfg = load_config()
    enroll_path = root / "data" / "prospective_cohort" / "enrollment_log.csv"
    beh_path = root / cfg["paths"]["behavior_csv"]
    h5_path = Path(cfg["paths"]["scrna_h5ad"])
    if not h5_path.is_absolute():
        h5_path = prospective_cohort_dir() / "scrna_integrated.h5ad"
    raw_dir = root / "data" / "prospective_cohort" / "raw"
    lock_path = root / cfg["paths"]["lock_record"]

    lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.exists() else {}
    target_stroke = int(cfg["enrollment"]["target_n_stroke_primary"])
    target_sham = int(cfg["enrollment"]["recommended_n_sham"])
    min_paired = int(cfg["qc_gates"]["min_stroke_paired_for_primary"])

    report: dict[str, Any] = {
        "osf_url": lock.get("osf_url"),
        "osf_doi": "10.17605/OSF.IO/PVHXN",
        "osf_registered": lock.get("osf_registered", False),
        "targets": {"stroke": target_stroke, "sham": target_sham},
    }

    # Enrollment log
    if enroll_path.exists():
        el = pd.read_csv(enroll_path)
        report["enrollment_log"] = {
            "path": str(enroll_path),
            "n_total": int(len(el)),
            "n_stroke": int((el["condition"].astype(str).str.lower() == "stroke").sum()),
            "n_sham": int((el["condition"].astype(str).str.lower() == "sham").sum()),
            "n_complete_primary_ready": int(
                (
                    (el["condition"].astype(str).str.lower() == "stroke")
                    & (el.get("behavior_complete", pd.Series(dtype=bool)).astype(str).str.lower() == "true")
                    & (el.get("scrna_pass_qc", pd.Series(dtype=bool)).astype(str).str.lower() == "true")
                ).sum()
            )
            if "behavior_complete" in el.columns
            else 0,
        }
    else:
        report["enrollment_log"] = {"path": str(enroll_path), "exists": False}

    # Behavior
    if beh_path.exists():
        beh = pd.read_csv(beh_path)
        stroke = beh[beh["condition"].astype(str).str.lower() == "stroke"]
        required = ["rotarod_latency_d7_sec", "mnss_d0", "mnss_d7", "scRNA_sample_id"]
        complete = stroke[required].notna().all(axis=1) if len(stroke) else pd.Series(dtype=bool)
        report["behavior"] = {
            "path": str(beh_path),
            "n_stroke_rows": int(len(stroke)),
            "n_stroke_behavior_complete": int(complete.sum()) if len(stroke) else 0,
        }
    else:
        report["behavior"] = {"exists": False, "path": str(beh_path)}

    # scRNA
    report["scrna"] = {
        "h5ad_exists": h5_path.exists(),
        "h5ad_path": str(h5_path),
        "raw_10x_dir": str(raw_dir),
        "raw_10x_exists": raw_dir.exists(),
    }
    if h5_path.exists():
        import scanpy as sc

        ad = sc.read_h5ad(h5_path, backed="r")
        report["scrna"]["n_cells"] = int(ad.n_obs)
        report["scrna"]["n_samples"] = int(ad.obs["sample_id"].nunique()) if "sample_id" in ad.obs else None

    n_ready = report.get("enrollment_log", {}).get("n_complete_primary_ready")
    if not n_ready:
        n_ready = report.get("behavior", {}).get("n_stroke_behavior_complete", 0)
    n_ready = int(n_ready or 0)

    report["primary_analysis_ready"] = bool(
        lock.get("osf_registered")
        and n_ready >= min_paired
        and report["scrna"].get("h5ad_exists")
    )
    report["missing_for_primary"] = []
    if not lock.get("osf_registered"):
        report["missing_for_primary"].append("OSF lock not recorded")
    if n_ready < min_paired:
        report["missing_for_primary"].append(
            f"need >= {min_paired} stroke animals with complete behavior + scRNA (have {n_ready})"
        )
    if not report["scrna"].get("h5ad_exists"):
        report["missing_for_primary"].append("scrna_integrated.h5ad missing — run process_prospective_scrna.py")

    return report
