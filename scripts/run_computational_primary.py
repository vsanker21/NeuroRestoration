#!/usr/bin/env python3
"""Evaluate OSF addendum computational primary endpoints CP1–CP4."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurorestoration.computational_primary import run_all


def main() -> None:
    report = run_all()
    print(json.dumps(report, indent=2, default=str))
    n = report["summary"]["n_passed"]
    total = report["summary"]["n_endpoints"]
    print(f"\nCP1–CP4: {n}/{total} passed")
    print(f"Wrote {ROOT / 'results' / 'computational_primary' / 'COMPUTATIONAL_PRIMARY_REPORT.json'}")


if __name__ == "__main__":
    main()
