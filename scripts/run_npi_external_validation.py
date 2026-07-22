#!/usr/bin/env python3
"""Full-gene NPI validation, HVG concordance, held-out cohort tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurorestoration.npi_external_validation import run_external_validation

if __name__ == "__main__":
    rep = run_external_validation()
    print(json.dumps(rep, indent=2)[:6000])
