"""Preregistered Recovery Index (RI) — locked definition only."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData

from .npi import _present_genes

ROOT = Path(__file__).resolve().parents[1]
LOCKED_CONFIG = ROOT / "config" / "recovery_index_preregistered.json"


def load_recovery_index_config(path: Path | None = None) -> dict[str, Any]:
    path = path or LOCKED_CONFIG
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if "LOCKED" not in cfg.get("status", ""):
        raise ValueError("Recovery Index config must be the locked preregistered file")
    return cfg


def config_integrity_hash(cfg: dict[str, Any] | None = None) -> str:
    """SHA256 of modules + weights for preregistration deposit."""
    cfg = cfg or load_recovery_index_config()
    payload = {
        "modules": cfg["modules"],
        "module_weights_default": cfg["module_weights_default"],
        "cell_type_weights": cfg["cell_type_weights"],
    }
    blob = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def score_recovery_modules(adata: AnnData, cfg: dict[str, Any]) -> AnnData:
    """Score each locked module; min 3 genes required per module."""
    for mod_name, genes in cfg["modules"].items():
        use = _present_genes(adata, genes)
        key = f"ri_{mod_name}"
        if len(use) < 3:
            adata.obs[key] = np.nan
            continue
        sc.tl.score_genes(adata, gene_list=use, score_name=key, use_raw=False)
    return adata


def compute_recovery_index(
    adata: AnnData,
    cell_type_col: str = "cell_type_major",
    config_path: Path | None = None,
) -> AnnData:
    """
    Compute per-cell Recovery Index from locked preregistered config.

    Does not use config/gene_modules.json (exploratory NPI).
    """
    cfg = load_recovery_index_config(config_path)
    adata = score_recovery_modules(adata, cfg)
    module_names = list(cfg["modules"].keys())
    weights_ct = cfg["cell_type_weights"]

    ri = np.zeros(adata.n_obs, dtype=np.float64)
    for i, ct in enumerate(adata.obs[cell_type_col].astype(str)):
        wdict = weights_ct.get(ct, weights_ct["default"])
        score = 0.0
        wsum = 0.0
        for mod in module_names:
            col = f"ri_{mod}"
            if col not in adata.obs.columns or pd.isna(adata.obs[col].iloc[i]):
                continue
            w = float(wdict.get(mod, 0.0))
            score += w * float(adata.obs[col].iloc[i])
            wsum += w
        ri[i] = score / wsum if wsum > 0 else np.nan
    adata.obs["RI"] = ri
    adata.uns["recovery_index"] = {
        "config_path": str(config_path or LOCKED_CONFIG),
        "integrity_hash": config_integrity_hash(cfg),
        "schema_version": cfg.get("schema_version"),
    }
    return adata


def aggregate_animal_ri(
    adata: AnnData,
    sample_col: str = "sample_id",
    cell_type_col: str = "cell_type_major",
    included_cell_types: list[str] | None = None,
) -> pd.DataFrame:
    """
    Per-animal RI per preregistered primary aggregation.

    Mean RI within each included cell type, then unweighted mean across types.
    """
    cfg = load_recovery_index_config()
    included = included_cell_types or cfg["primary_analysis"]["ri_aggregation"]["cell_types_included"]
    rows: list[dict[str, Any]] = []
    for sid in adata.obs[sample_col].unique():
        sub = adata[adata.obs[sample_col] == sid]
        type_means = []
        for ct in included:
            m = sub.obs[cell_type_col] == ct
            if m.sum() < 10:
                continue
            type_means.append(float(sub.obs.loc[m, "RI"].mean()))
        rows.append(
            {
                "sample_id": sid,
                "animal_id": sub.obs.get("animal_id", pd.Series([sid])).iloc[0]
                if "animal_id" in sub.obs.columns
                else sid,
                "n_cells": int(sub.n_obs),
                "ri_primary": float(np.mean(type_means)) if type_means else np.nan,
                "n_cell_types_used": len(type_means),
                "dataset": sub.obs["dataset"].iloc[0] if "dataset" in sub.obs.columns else "",
            }
        )
    return pd.DataFrame(rows)


def simulate_recovery_scores(n: int, seed: int = 42) -> pd.DataFrame:
    """Placeholder recovery covariate for power analysis simulations only."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "animal_id": [f"mouse_{i}" for i in range(n)],
            "composite_recovery_score": rng.normal(0, 1, size=n),
        }
    )
