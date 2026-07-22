"""Neurorestoration Potential Index (NPI) — project core metric."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData

ROOT = Path(__file__).resolve().parents[1]


def load_gene_modules(path: Path | None = None) -> dict[str, Any]:
    path = path or ROOT / "config" / "gene_modules.json"
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _present_genes(adata: AnnData, genes: list[str]) -> list[str]:
    upper_map = {g.upper(): g for g in adata.var_names}
    out = []
    for g in genes:
        if g in adata.var_names:
            out.append(g)
        elif g.upper() in upper_map:
            out.append(upper_map[g.upper()])
    return list(dict.fromkeys(out))


def score_modules(adata: AnnData, modules: dict[str, list[str]]) -> AnnData:
    for name, genes in modules.items():
        use = _present_genes(adata, genes)
        key = f"npi_{name}"
        if len(use) < 3:
            adata.obs[key] = np.nan
            continue
        sc.tl.score_genes(adata, gene_list=use, score_name=key, use_raw=adata.raw is not None)
    return adata


def compute_npi(adata: AnnData, cell_type_col: str = "cell_type_major") -> AnnData:
    cfg = load_gene_modules()
    module_names = list(cfg["modules"].keys())
    adata = score_modules(adata, cfg["modules"])
    weights = cfg["npi_celltype_weights"]

    npi = np.zeros(adata.n_obs, dtype=np.float64)
    for i, ct in enumerate(adata.obs[cell_type_col].astype(str)):
        wdict = weights.get(ct, weights["default"])
        score = 0.0
        wsum = 0.0
        for mod in module_names:
            col = f"npi_{mod}"
            if col not in adata.obs or pd.isna(adata.obs[col].iloc[i]):
                continue
            w = wdict.get(mod, 0.0)
            score += w * float(adata.obs[col].iloc[i])
            wsum += w
        npi[i] = score / wsum if wsum > 0 else np.nan
    adata.obs["NPI"] = npi
    return adata
