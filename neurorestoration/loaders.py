"""Load GEO processed count matrices into AnnData objects."""
from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from scipy.io import mmread
from scipy.sparse import csr_matrix

from .metadata_geo import enrich_from_soft_title, parse_soft_sample_titles

ROOT = Path(__file__).resolve().parents[1]

_SOFT_CACHE: dict[str, dict[str, dict[str, str]]] = {}


def _soft_meta(dataset_id: str, root: Path) -> dict[str, dict[str, str]]:
    if dataset_id in _SOFT_CACHE:
        return _SOFT_CACHE[dataset_id]
    soft = root / "data" / "geo" / "young_aged_brain_blood_scrna" / "GSE225948_family.soft.gz"
    if dataset_id == "GSE225948" and soft.exists():
        _SOFT_CACHE[dataset_id] = parse_soft_sample_titles(soft)
    else:
        _SOFT_CACHE[dataset_id] = {}
    return _SOFT_CACHE[dataset_id]


def _read_10x_mtx(prefix: Path) -> AnnData:
    """GEO flat naming: {prefix}_matrix.mtx.gz etc."""
    with gzip.open(f"{prefix}_matrix.mtx.gz", "rb") as f:
        x = csr_matrix(mmread(f)).T
    barcodes = pd.read_csv(f"{prefix}_barcodes.tsv.gz", header=None, sep="\t")[0].astype(str)
    feat_path = Path(f"{prefix}_genes.tsv.gz")
    if not feat_path.exists():
        feat_path = Path(f"{prefix}_features.tsv.gz")
    features = pd.read_csv(feat_path, header=None, sep="\t")
    if features.shape[1] >= 2:
        genes = features.iloc[:, 1].astype(str).values
    else:
        genes = features.iloc[:, 0].astype(str).values
    x = x[: len(barcodes), : len(genes)]
    adata = AnnData(X=x, obs=pd.DataFrame(index=barcodes.values), var=pd.DataFrame(index=genes))
    adata.var_names_make_unique()
    adata.obs_names_make_unique()
    return adata


def _read_csv_counts(counts_path: Path, meta_path: Path | None) -> AnnData:
    with gzip.open(counts_path, "rt") as f:
        df = pd.read_csv(f, index_col=0)
    x = csr_matrix(df.T.values.astype(np.float32))
    obs = pd.DataFrame(index=df.columns.astype(str))
    var = pd.DataFrame(index=df.index.astype(str))
    adata = AnnData(X=x, obs=obs, var=var)
    if meta_path and meta_path.exists():
        with gzip.open(meta_path, "rt") as f:
            meta = pd.read_csv(f, index_col=0)
        meta.index = meta.index.astype(str)
        obs = obs.join(meta, how="left")
        adata.obs = obs
    adata.var_names_make_unique()
    adata.obs_names_make_unique()
    return adata


def _parse_gse174574_sample(name: str, cfg: dict[str, Any]) -> dict[str, Any]:
    cond = "stroke" if "MCAO" in name.upper() else "sham"
    return {
        "condition": cond,
        "time_days": cfg.get("default_time_days", 1),
        "age_group": cfg.get("default_age_group", "young_adult"),
    }


def _parse_gse233813_sample(name: str, cfg: dict[str, Any]) -> dict[str, Any]:
    time_map = cfg.get("parse", {}).get("time", {})
    time_days = 0
    for key, val in time_map.items():
        if key in name:
            time_days = val
            break
    return {
        "condition": "stroke" if time_days > 0 else "sham",
        "time_days": time_days,
        "age_group": cfg.get("default_age_group", "adult"),
    }


def _age_group_from_weeks(age_str: str) -> str:
    s = str(age_str).upper()
    m = re.search(r"W(\d+)", s)
    if m:
        w = int(m.group(1))
        return "young" if w <= 12 else "aged"
    if "aged" in s.lower() or "old" in s.lower():
        return "aged"
    return "young_adult"


def _parse_gse225948_obs(adata: AnnData, gsm: str) -> None:
    if "treatment" in adata.obs.columns:
        tr = adata.obs["treatment"].astype(str).str.lower()
        adata.obs["condition"] = np.where(tr.str.contains("sham"), "sham", "stroke")
    else:
        adata.obs["condition"] = "unknown"
    if "age" in adata.obs.columns:
        adata.obs["age_group"] = adata.obs["age"].map(_age_group_from_weeks)
    else:
        adata.obs["age_group"] = "unknown"
    fname = gsm
    if "Day 2" in fname or "day 2" in fname.lower():
        adata.obs["time_days"] = 2
    elif "Day 14" in fname or "day 14" in fname.lower():
        adata.obs["time_days"] = 14
    else:
        adata.obs["time_days"] = np.nan


def discover_10x_samples(extract_dir: Path) -> list[str]:
    prefixes: set[str] = set()
    for p in extract_dir.glob("*_matrix.mtx.gz"):
        prefixes.add(str(p).replace("_matrix.mtx.gz", ""))
    return sorted(prefixes)


def load_dataset(cfg: dict[str, Any], root: Path | None = None) -> list[AnnData]:
    root = root or ROOT
    base = root / cfg["path"]
    fmt = cfg["format"]
    dataset_id = cfg["id"]
    adatas: list[AnnData] = []

    if fmt == "10x_mtx":
        for prefix in discover_10x_samples(base):
            name = Path(prefix).name
            adata = _read_10x_mtx(Path(prefix))
            if dataset_id == "GSE174574":
                meta = _parse_gse174574_sample(name, cfg)
            elif dataset_id == "GSE233813":
                meta = _parse_gse233813_sample(name, cfg)
            else:
                meta = {"condition": "unknown", "time_days": np.nan, "age_group": "unknown"}
            for k, v in meta.items():
                adata.obs[k] = v
            adata.obs["sample_id"] = name
            adata.obs["gsm"] = name.split("_")[0] if name.startswith("GSM") else name
            adata.obs["dataset"] = dataset_id
            adata.obs["study_role"] = cfg.get("role", "")
            adatas.append(adata)

    elif fmt == "csv_counts":
        pattern = cfg.get("include_pattern", "")
        for counts in sorted(base.glob(f"*{pattern}*counts.csv.gz")):
            if cfg.get("exclude_pattern") and cfg["exclude_pattern"].lower() in counts.name.lower():
                continue
            meta_path = Path(str(counts).replace("_counts.csv.gz", "_metadata.csv.gz"))
            adata = _read_csv_counts(counts, meta_path if meta_path.exists() else None)
            gsm = counts.name.split("_")[0]
            soft = _soft_meta(dataset_id, root)
            if gsm in soft:
                parsed = enrich_from_soft_title(soft[gsm])
                for k, v in parsed.items():
                    adata.obs[k] = v
            else:
                _parse_gse225948_obs(adata, counts.name)
            if "aged" in counts.name.lower() and "age_group" not in adata.obs:
                adata.obs["age_group"] = "aged"
            adata.obs["sample_id"] = counts.stem.replace(".csv", "")
            adata.obs["gsm"] = gsm
            adata.obs["dataset"] = dataset_id
            adata.obs["study_role"] = cfg.get("role", "")
            adatas.append(adata)
    else:
        raise ValueError(f"Unknown format {fmt}")

    return adatas


def load_mouse_atlas_config(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or ROOT / "config" / "datasets_mouse.json"
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def load_all_mouse_samples(config_path: Path | None = None) -> list[AnnData]:
    cfg = load_mouse_atlas_config(config_path)
    samples: list[AnnData] = []
    for ds in cfg["integrative_atlas"]["datasets"]:
        samples.extend(load_dataset(ds))
    return samples
