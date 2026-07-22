#!/usr/bin/env python3
"""Run RI robustness analyses (null modules, coverage, LOO, RI vs NPI)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurorestoration.ri_validation import run_full_ri_validation

ATLAS = ROOT / "results" / "mouse_atlas" / "mouse_integrated_atlas.h5ad"
OUT = ROOT / "results" / "ri_validation"


def main() -> int:
    if not ATLAS.exists():
        print(f"Missing atlas: {ATLAS}\nRun: python run_mouse_atlas.py")
        return 1
    rep = run_full_ri_validation(ATLAS, OUT, n_null_iter=100)
    print(json.dumps({k: rep[k] for k in rep if k not in ("module_coverage_by_cohort", "null_random_modules")}, indent=2)[:4000])
    print(f"\nWrote {OUT / 'ri_validation_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
