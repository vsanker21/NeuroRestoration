#!/usr/bin/env python3
"""Re-run advanced analyses that failed in the first pass."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import scanpy as sc

ROOT = Path(__file__).resolve().parents[1]
MOUSE = ROOT / "results" / "mouse_atlas" / "mouse_integrated_atlas.h5ad"


def main() -> None:
    adata = sc.read_h5ad(MOUSE)
    report = {}

    from neurorestoration.advanced.cellrank_palantir import run_cellrank, run_palantir

    out = ROOT / "results" / "advanced" / "cellrank_palantir"
    out.mkdir(parents=True, exist_ok=True)
    cr = {}
    for ct, ds in {"endothelial": ["GSE174574", "GSE225948", "GSE233813"], "opc": ["GSE233813", "GSE174574"]}.items():
        try:
            cr[f"{ct}_cellrank"] = run_cellrank(adata, ct, out, datasets=ds, max_cells=8000)
            cr[f"{ct}_palantir"] = run_palantir(adata, ct, out, datasets=ds, max_cells=5000)
        except Exception as e:
            cr[ct] = str(e)
    (out / "report.json").write_text(json.dumps(cr, indent=2, default=str), encoding="utf-8")
    report["cellrank_palantir"] = cr

    from neurorestoration.advanced.latent_states import run_mofa

    try:
        pb = run_mofa(adata, ROOT / "results" / "advanced" / "latent_states", n_factors=5)
        report["mofa"] = {"n_samples": int(pb.n_obs)}
    except Exception as e:
        report["mofa"] = str(e)

    from neurorestoration.advanced.celloracle_tf import run_tf_perturbation

    try:
        df = run_tf_perturbation(adata, ROOT / "results" / "advanced" / "tf_perturbation")
        report["tf"] = {"rows": len(df)}
    except Exception as e:
        report["tf"] = str(e)

    from neurorestoration.advanced.samap_align import run_samap_lite

    try:
        report["samap"] = run_samap_lite(ROOT, ROOT / "results" / "advanced" / "samap_lite")
    except Exception as e:
        report["samap"] = str(e)

    (ROOT / "results" / "advanced" / "retry_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
