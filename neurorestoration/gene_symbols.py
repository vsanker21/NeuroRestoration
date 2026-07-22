"""Resolve curated gene symbols to AnnData var_names (HVG-restricted atlases)."""
from __future__ import annotations

from typing import Iterable

from anndata import AnnData


def build_symbol_index(adata: AnnData) -> dict[str, str]:
    """Map normalized symbols -> var_name present in adata."""
    index: dict[str, str] = {}
    for var_name in adata.var_names.astype(str):
        for key in (var_name, var_name.upper(), var_name.lower(), var_name.capitalize()):
            index.setdefault(key, var_name)
    for col in ("gene_symbols", "gene_symbol", "symbol", "features"):
        if col not in adata.var.columns:
            continue
        for var_name, sym in adata.var[col].astype(str).items():
            if not sym or sym.lower() == "nan":
                continue
            for key in (sym, sym.upper(), sym.lower(), sym.capitalize()):
                index.setdefault(key, str(var_name))
    return index


def resolve_genes_to_varnames(
    adata: AnnData,
    genes: Iterable[str],
    *,
    min_genes: int = 3,
) -> tuple[list[str], list[str], dict[str, str]]:
    """
    Return (matched_var_names, missing_symbols, symbol_to_varname).

    Raises ValueError if fewer than min_genes match (caller may catch and report).
    """
    index = build_symbol_index(adata)
    matched: list[str] = []
    missing: list[str] = []
    mapping: dict[str, str] = {}
    seen: set[str] = set()
    for gene in genes:
        sym = str(gene).strip()
        if not sym:
            continue
        var = index.get(sym) or index.get(sym.upper()) or index.get(sym.capitalize())
        if var and var not in seen:
            seen.add(var)
            matched.append(var)
            mapping[sym] = var
        else:
            missing.append(sym)
    if len(matched) < min_genes:
        raise ValueError(
            f"matched {len(matched)} genes (need >={min_genes}); "
            f"atlas has {adata.n_vars} features; missing examples: {missing[:8]}"
        )
    return matched, missing, mapping
