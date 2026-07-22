"""Mouse–rat gene symbol harmonization for cross-species module comparison."""
from __future__ import annotations

import re

import pandas as pd
from anndata import AnnData


def _is_symbol(name: str) -> bool:
    if not name or len(name) > 20:
        return False
    if name.startswith("ENS"):
        return False
    return bool(re.match(r"^[A-Za-z][A-Za-z0-9.-]*$", name))


def harmonize_symbols(adata: AnnData, target_case: str = "title") -> AnnData:
    """Normalize var names to gene symbols (rat 10x: Ensembl + symbol in features)."""
    symbols = []
    for g in adata.var_names.astype(str):
        if _is_symbol(g):
            symbols.append(g)
        else:
            symbols.append(g)
    if target_case == "title":
        symbols = [s[0].upper() + s[1:] if len(s) > 1 and _is_symbol(s) else s for s in symbols]
    elif target_case == "upper":
        symbols = [s.upper() if _is_symbol(s) else s for s in symbols]
    adata.var["native_id"] = adata.var_names.astype(str)
    adata.var_names = pd.Index(symbols)
    adata.var_names_make_unique()
    return adata


def ortholog_overlap_stats(mouse_genes: list[str], rat_genes: list[str]) -> dict[str, float]:
    m = {g.upper() for g in mouse_genes if _is_symbol(g)}
    r = {g.upper() for g in rat_genes if _is_symbol(g)}
    shared = m & r
    return {
        "n_mouse": len(m),
        "n_rat": len(r),
        "n_shared": len(shared),
        "fraction_mouse": len(shared) / max(len(m), 1),
        "fraction_rat": len(shared) / max(len(r), 1),
    }
