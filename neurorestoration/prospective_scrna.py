"""Load and QC prospective validation cohort scRNA (10x) — no NPI."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import scanpy as sc
from anndata import AnnData

from .cache_paths import prospective_cohort_dir
from .annotate import annotate_sample
from .loaders import _read_10x_mtx, discover_10x_samples
from .qc import preprocess_sample

ROOT = Path(__file__).resolve().parents[1]


def load_prospective_config() -> dict[str, Any]:
    return json.loads((ROOT / "config" / "prospective_cohort.json").read_text(encoding="utf-8"))


def _link_behavior_metadata(adata: AnnData, behavior: pd.DataFrame) -> AnnData:
    beh = behavior.copy()
    if "scRNA_sample_id" not in beh.columns:
        raise ValueError("behavior.csv must include scRNA_sample_id column")
    meta = beh.set_index("scRNA_sample_id")
    for sid in adata.obs["sample_id"].unique():
        m = adata.obs["sample_id"] == sid
        if sid not in meta.index:
            continue
        row = meta.loc[sid]
        for col in ["animal_id", "condition", "molecular_timepoint_days"]:
            if col in meta.columns:
                adata.obs.loc[m, col] = row[col]
    return adata


def load_prospective_10x(
    raw_dir: Path | None = None,
    behavior_csv: Path | None = None,
    min_cells: int = 3000,
) -> AnnData:
    """
    Load one 10x library per subdirectory/prefix under raw_dir; merge with behavior links.

    Expected layout: data/prospective_cohort/raw/{sample_id}/ or flat GSM*_matrix.mtx.gz
    """
    cfg = load_prospective_config()
    raw_dir = raw_dir or (ROOT / "data" / "prospective_cohort" / "raw")
    behavior_csv = behavior_csv or (ROOT / cfg["paths"]["behavior_csv"])
    if not raw_dir.exists():
        raise FileNotFoundError(f"No raw 10x directory: {raw_dir}")

    prefixes = discover_10x_samples(raw_dir)
    if not prefixes:
        raise FileNotFoundError(f"No 10x samples found under {raw_dir}")

    behavior = pd.read_csv(behavior_csv) if behavior_csv.exists() else pd.DataFrame()
    adatas: list[AnnData] = []
    for prefix in prefixes:
        name = Path(prefix).name
        ad = _read_10x_mtx(Path(prefix))
        ad.obs["sample_id"] = name
        ad.obs["dataset"] = cfg["dataset_label"]
        ad = preprocess_sample(ad)
        if ad.n_obs < min_cells:
            print(f"WARNING: {name} has {ad.n_obs} cells after QC (< {min_cells})")
        adatas.append(ad)

    out = sc.concat(adatas, join="outer", label="batch", index_unique="-")
    out.obs["dataset"] = cfg["dataset_label"]
    if len(behavior):
        out = _link_behavior_metadata(out, behavior)
    annotate_sample(out)
    return out


def write_prospective_h5ad(adata: AnnData, path: Path | None = None) -> Path:
    cfg = load_prospective_config()
    path = path or (prospective_cohort_dir() / "scrna_integrated.h5ad")
    path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(path)
    return path
