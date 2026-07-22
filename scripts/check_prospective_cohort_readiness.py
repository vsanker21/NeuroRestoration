#!/usr/bin/env python3
"""Report enrollment / behavior / scRNA status vs preregistered targets."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurorestoration.prospective_readiness import check_cohort_readiness

OUT = ROOT / "results" / "prospective_primary_validation"


def main() -> None:
    report = check_cohort_readiness()
    OUT.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2)
    (OUT / "cohort_readiness_report.json").write_text(text, encoding="utf-8")
    print(text)
    if report.get("primary_analysis_ready"):
        print("\nREADY: python scripts/run_prospective_primary_analysis.py")
    else:
        print("\nNOT READY for primary analysis:")
        for item in report.get("missing_for_primary", []):
            print(f"  - {item}")


if __name__ == "__main__":
    main()
