#!/usr/bin/env python3
"""Process 10x scRNA from data/prospective_cohort/raw/ -> scrna_integrated.h5ad."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurorestoration.prospective_readiness import check_cohort_readiness
from neurorestoration.prospective_scrna import load_prospective_10x, write_prospective_h5ad


def main() -> None:
    cfg = json.loads((ROOT / "config" / "prospective_cohort.json").read_text(encoding="utf-8"))
    min_cells = int(cfg["enrollment"]["scrna_minimum_cells_per_animal"])
    adata = load_prospective_10x(min_cells=min_cells)
    out = write_prospective_h5ad(adata)
    print(json.dumps({"n_cells": adata.n_obs, "n_samples": adata.obs["sample_id"].nunique(), "output": str(out)}, indent=2))
    ready = check_cohort_readiness()
    print("\nReadiness:", json.dumps(ready, indent=2))


if __name__ == "__main__":
    main()
