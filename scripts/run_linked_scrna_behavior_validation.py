#!/usr/bin/env python3
"""
Phase 3: Run locked RI vs linked behavior when a cohort has behavior_linkable=true
or an author CSV is present.

Reads config/linked_scrna_behavior_cohorts.json and behavior_linkage_audit.csv.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PY = sys.executable
AUDIT = ROOT / "results" / "public_validation" / "behavior_linkage_audit.csv"
CFG = ROOT / "config" / "linked_scrna_behavior_cohorts.json"


def main() -> None:
    if not CFG.exists():
        print(f"Missing {CFG}")
        sys.exit(1)

    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    linkable_geo: set[str] = set()
    if AUDIT.exists():
        import pandas as pd

        df = pd.read_csv(AUDIT)
        linkable_geo = set(df.loc[df["behavior_linkable"] == True, "gse_id"].astype(str))

    reports = []
    for cohort in cfg.get("cohorts", []):
        gse = cohort["gse_id"]
        beh_path = ROOT / cohort.get("behavior_csv", "")
        has_author_csv = beh_path.exists()
        geo_linkable = gse in linkable_geo

        if cohort.get("data_type") == "bulk" and has_author_csv:
            subprocess.run([PY, str(ROOT / "scripts" / "run_gse208605_behavior_correlation.py")], cwd=ROOT, check=False)
            rep_path = ROOT / "results" / "public_validation" / "linked_behavior" / "GSE208605" / f"{gse}_behavior_correlation_report.json"
            if rep_path.exists():
                reports.append(json.loads(rep_path.read_text(encoding="utf-8")))
            continue

        if cohort.get("data_type") == "scrna" and (geo_linkable or has_author_csv):
            h5ad = ROOT / cohort.get("h5ad_path", f"results/public_validation/{gse}/{gse}.h5ad")
            if not h5ad.exists():
                reports.append({"gse_id": gse, "executed": False, "reason": f"missing {h5ad}"})
                continue
            from neurorestoration.linked_behavior_validation import run_scrna_behavior_correlation

            reports.append(
                run_scrna_behavior_correlation(
                    h5ad,
                    beh_path,
                    cohort_meta=cohort,
                )
            )
        else:
            reports.append(
                {
                    "gse_id": gse,
                    "executed": False,
                    "reason": "awaiting behavior_linkable GEO series or author CSV",
                    "geo_linkable": geo_linkable,
                    "has_author_csv": has_author_csv,
                }
            )

    out_dir = ROOT / "results" / "public_validation" / "linked_behavior"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"cohorts": reports, "n_executed": sum(1 for r in reports if r.get("executed"))}
    out = out_dir / "LINKED_BEHAVIOR_VALIDATION_SUMMARY.json"
    out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
