#!/usr/bin/env python3
"""Run native CellOracle GRN on EC/OPC subset (WSL neurorestoration_celloracle)."""
from __future__ import annotations

import sys
from pathlib import Path

import scanpy as sc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurorestoration.advanced.celloracle_grn import run_celloracle_grn

if __name__ == "__main__":
    out = ROOT / "results" / "advanced" / "celloracle_grn"
    out.mkdir(parents=True, exist_ok=True)
    subset = out / "ec_opc_subset.h5ad"
    if not subset.exists():
        raise FileNotFoundError(
            f"Missing {subset}; run: conda activate neurorestoration_full && "
            "python scripts/prepare_celloracle_subset.py"
        )
    adata = sc.read_h5ad(subset)
    rep = run_celloracle_grn(adata, out, max_cells=3000)
    print(rep)
