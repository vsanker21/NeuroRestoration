#!/usr/bin/env python3
"""Permutation/bootstrap tests for CellRank fate shifts (age groups)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    cr_dir = ROOT / "results" / "advanced" / "cellrank_palantir"
    specs = {
        "endothelial": ["GSE174574", "GSE225948", "GSE233813"],
        "opc": ["GSE233813", "GSE174574"],
    }
    missing = [ct for ct in specs if not (cr_dir / f"{ct}_cellrank.h5ad").exists()]
    if missing:
        import scanpy as sc

        from neurorestoration.advanced.cellrank_palantir import run_cellrank

        atlas = sc.read_h5ad(ROOT / "results" / "mouse_atlas" / "mouse_integrated_atlas.h5ad")
        cr_dir.mkdir(parents=True, exist_ok=True)
        for ct in missing:
            print(f"Running CellRank for {ct}...")
            run_cellrank(atlas, ct, cr_dir, datasets=specs[ct], max_cells=8000)

    from neurorestoration.cellrank_permutation import run_all

    rep = run_all(cr_dir)
    print(json.dumps(rep, indent=2)[:3500])
    return 0


if __name__ == "__main__":
    sys.exit(main())
