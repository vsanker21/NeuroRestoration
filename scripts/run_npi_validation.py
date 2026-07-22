#!/usr/bin/env python3
"""Run NPI validation suite and write results/npi_validation/."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurorestoration.npi_external_validation import run_external_validation
from neurorestoration.npi_validation import run_full_validation

if __name__ == "__main__":
    atlas = ROOT / "results" / "mouse_atlas" / "mouse_integrated_atlas.h5ad"
    out = ROOT / "results" / "npi_validation"
    rep = run_full_validation(atlas, out)
    ext = run_external_validation(hvg_atlas_path=atlas, out_dir=out)
    rep["external_validation"] = ext
    (out / "npi_validation_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in rep if k not in ("null_random_modules", "external_validation")}, indent=2)[:3500])
    print("--- external ---")
    print(json.dumps(ext, indent=2)[:2500])
