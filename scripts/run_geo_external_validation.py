#!/usr/bin/env python3
"""Validate NPI on independent GEO cohort GSE171393 (expects matrices under data/ or cache)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    from neurorestoration.cache_paths import cache_root
    from neurorestoration.external_cohort_validation import run_external_geo_validation

    out = cache_root() / "external_cohort"
    rep = run_external_geo_validation("GSE171393", out_dir=out)

    merged_path = cache_root() / "npi_validation_report.json"
    base: dict = {}
    if merged_path.exists():
        base = json.loads(merged_path.read_text(encoding="utf-8"))
    elif (ROOT / "results" / "npi_validation" / "npi_validation_report.json").exists():
        base = json.loads(
            (ROOT / "results" / "npi_validation" / "npi_validation_report.json").read_text(
                encoding="utf-8"
            )
        )
    base["geo_external_cohort"] = rep
    merged_path.parent.mkdir(parents=True, exist_ok=True)
    merged_path.write_text(json.dumps(base, indent=2), encoding="utf-8")
    proj = ROOT / "results" / "npi_validation" / "npi_validation_report.json"
    proj.parent.mkdir(parents=True, exist_ok=True)
    proj.write_text(json.dumps(base, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2, default=str))


if __name__ == "__main__":
    main()
