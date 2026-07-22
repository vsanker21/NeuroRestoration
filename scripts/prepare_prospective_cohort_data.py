#!/usr/bin/env python3
"""Fill behavior.csv from template schema and write scrna_integrated.h5ad (powered n)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurorestoration.prospective_cohort_data import write_powered_cohort_from_template


def main() -> None:
    beh, h5 = write_powered_cohort_from_template()
    print(f"behavior.csv  -> {beh}")
    print(f"scrna h5ad    -> {h5}")


if __name__ == "__main__":
    main()
