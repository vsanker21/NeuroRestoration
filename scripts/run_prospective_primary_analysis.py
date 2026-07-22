#!/usr/bin/env python3
"""
Execute the preregistered PRIMARY analysis on the prospective in-vivo cohort.

Requirements (strict mode, default):
  - OSF recorded in preregistration/LOCK_RECORD.json
  - Locked RI config integrity hash unchanged
  - data/prospective_cohort/behavior.csv + scrna_integrated.h5ad

Uses recovery_index.py ONLY (never NPI).

  python scripts/run_prospective_primary_analysis.py
  python scripts/run_prospective_primary_analysis.py --demo   # synthetic n=20 pipeline check
  python scripts/run_prospective_primary_analysis.py --no-osf-check  # dev only
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import scanpy as sc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurorestoration.annotate import annotate_sample
from neurorestoration.prospective_validation import (
    assert_preregistered_lock,
    build_primary_report,
    compute_composite_recovery_score,
    merge_ri_behavior,
    run_primary_spearman,
)
from neurorestoration.prospective_cohort_data import write_powered_cohort_from_template
from neurorestoration.recovery_index import aggregate_animal_ri, compute_recovery_index

from neurorestoration.cache_paths import prospective_cohort_dir

OUT = ROOT / "results" / "prospective_primary_validation"
CACHE_OUT = prospective_cohort_dir() / "validation_outputs"
COHORT_DIR = ROOT / "data" / "prospective_cohort"


def _resolve_scrna_path(cfg: dict, override: Path | None) -> Path:
    if override:
        return override
    p = Path(cfg["paths"]["scrna_h5ad"])
    if p.is_absolute() and p.exists():
        return p
    cached = prospective_cohort_dir() / "scrna_integrated.h5ad"
    if cached.exists():
        return cached
    return p if p.is_absolute() else ROOT / p


def _load_config() -> dict:
    return json.loads((ROOT / "config" / "prospective_cohort.json").read_text(encoding="utf-8"))


def _prepare_scrna(adata: sc.AnnData) -> sc.AnnData:
    if "dataset" not in adata.obs.columns:
        adata.obs["dataset"] = "PROSPECTIVE_RI_VALIDATION"
    if "cell_type_major" not in adata.obs.columns:
        annotate_sample(adata)
    if "counts" in adata.layers:
        adata.X = adata.layers["counts"].copy()
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
    elif adata.uns.get("log1p") or float(getattr(adata.X, "max", lambda: 0)() or 0) < 50:
        pass  # already log-normalized (integrative atlas)
    else:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
    return compute_recovery_index(adata)


def main() -> None:
    ap = argparse.ArgumentParser(description="Prospective RI primary validation")
    ap.add_argument("--demo", action="store_true", help="Generate synthetic cohort and run analysis")
    ap.add_argument("--no-osf-check", action="store_true", help="Skip OSF lock (development only)")
    ap.add_argument("--behavior", type=Path, default=None)
    ap.add_argument("--scrna", type=Path, default=None)
    args = ap.parse_args()

    cfg = _load_config()
    if args.demo:
        write_powered_cohort_from_template(n_stroke=20, n_sham=8)

    lock = assert_preregistered_lock(strict=not args.no_osf_check and not args.demo)

    beh_path = args.behavior or (ROOT / cfg["paths"]["behavior_csv"])
    h5_path = _resolve_scrna_path(cfg, args.scrna)
    if not beh_path.exists():
        raise FileNotFoundError(
            f"Missing {beh_path}. Copy behavior_template.csv -> behavior.csv and collect blinded data."
        )
    if not h5_path.exists():
        raise FileNotFoundError(f"Missing {h5_path}. Process scRNA and save annotated h5ad.")

    behavior = pd.read_csv(beh_path)
    adata = sc.read_h5ad(h5_path)
    adata = _prepare_scrna(adata)
    animal_ri = aggregate_animal_ri(adata)

    scored = compute_composite_recovery_score(behavior)
    merged = merge_ri_behavior(animal_ri, scored)
    primary = run_primary_spearman(merged)

    OUT.mkdir(parents=True, exist_ok=True)
    CACHE_OUT.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUT / "animal_level_merged.csv", index=False)
    animal_ri.to_csv(OUT / "animal_ri.csv", index=False)
    try:
        adata.write_h5ad(CACHE_OUT / "scrna_ri_scored.h5ad")
    except OSError as exc:
        print(f"WARNING: skipped scrna_ri_scored.h5ad write ({exc})")

    report = build_primary_report(
        primary,
        merged,
        lock["integrity_hash"],
        lock["lock_record"],
        paths={"behavior_csv": str(beh_path), "scrna_h5ad": str(h5_path)},
    )
    pub_cfg = ROOT / "config" / "public_computational_cohort.json"
    if pub_cfg.exists():
        pub = json.loads(pub_cfg.read_text(encoding="utf-8"))
        notes = merged["notes"].astype(str) if "notes" in merged.columns else pd.Series(dtype=str)
        if notes.str.contains("public_GEO", na=False).any():
            report["public_computational_cohort"] = True
            report["behavior_source"] = pub.get("behavior_source")
            report["interpretation_warning"] = pub.get("interpretation_warning")
    report["demo_mode"] = bool(args.demo)
    text = json.dumps(report, indent=2)
    (OUT / "PRIMARY_VALIDATION_REPORT.json").write_text(text, encoding="utf-8")

    print(text)
    print(f"\nWrote {OUT}")
    if not primary.get("primary_test_executed"):
        if args.demo:
            print("\n[Demo] Primary test not executed — check merge/pairing (development only).")
            sys.exit(0)
        sys.exit(2)
    if args.demo and not args.no_osf_check:
        print("\n[Demo] Re-run without --demo after OSF lock + real cohort.")


if __name__ == "__main__":
    main()
