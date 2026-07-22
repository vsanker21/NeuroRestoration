#!/usr/bin/env python3
"""Write EC/OPC subset compatible with older anndata (celloracle env)."""
from __future__ import annotations

import sys
from pathlib import Path

import scanpy as sc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

INP = ROOT / "results" / "mouse_atlas" / "mouse_integrated_atlas.h5ad"
OUT = ROOT / "results" / "advanced" / "celloracle_grn" / "ec_opc_subset.h5ad"


def main() -> None:
    adata = sc.read_h5ad(INP)
    sub = adata[adata.obs["cell_type_major"].isin(["endothelial", "opc"])].copy()
    for k in list(sub.uns.keys()):
        if k in ("log1p",):
            del sub.uns[k]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sub.write_h5ad(OUT)
    print(f"Wrote {OUT} n_obs={sub.n_obs}")


if __name__ == "__main__":
    main()
