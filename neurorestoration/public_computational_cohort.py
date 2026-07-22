"""
Build prospective-validation inputs from public GEO scRNA (computational execution).

Behavior is a literature-based kinetic PROXY from time_days post-stroke — NOT measured
rotarod/mNSS. This does NOT satisfy the OSF preregistered in-vivo primary claim; it
executes the locked analysis code on the best available public paired data.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scanpy as sc

from .cache_paths import prospective_cohort_dir

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "public_computational_cohort.json"

# Fixed literature-style recovery kinetics (Carmichael/Wahl-style monotonic subacute gain).
# Constants frozen; not fit to RI outcomes.
SHAM_ROTAROD_SEC = 120.0
STROKE_MNSS_D0 = 14.0
ROTAROD_FRAC_AT_DAY = {0: 0.30, 1: 0.38, 2: 0.42, 3: 0.48, 7: 0.65, 14: 0.88}
MNSS_IMPROVE_PER_DAY = 0.85


def load_public_config() -> dict[str, Any]:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def _cohort_paths(cfg: dict[str, Any]) -> tuple[Path, Path]:
    beh = ROOT / cfg["paths"]["behavior_csv"]
    h5 = prospective_cohort_dir() / "scrna_integrated.h5ad"
    return beh, h5


def _rotarod_proxy(time_days: float) -> float:
    t = float(time_days)
    keys = sorted(ROTAROD_FRAC_AT_DAY.keys())
    if t in ROTAROD_FRAC_AT_DAY:
        frac = ROTAROD_FRAC_AT_DAY[t]
    else:
        xs = np.array(keys, dtype=float)
        ys = np.array([ROTAROD_FRAC_AT_DAY[k] for k in keys])
        frac = float(np.interp(t, xs, ys))
    return SHAM_ROTAROD_SEC * frac


def _mnss_d7_proxy(time_days: float) -> float:
    return max(0.0, STROKE_MNSS_D0 - MNSS_IMPROVE_PER_DAY * float(time_days))


def build_behavior_proxy_table(meta: pd.DataFrame) -> pd.DataFrame:
    """One row per library; stroke gets kinetic proxy, sham for baseline."""
    rows: list[dict[str, Any]] = []
    for _, r in meta.iterrows():
        sid = str(r["sample_id"])
        cond = str(r["condition"]).lower()
        t = float(r.get("time_days", 0) or 0)
        animal = sid
        if cond == "sham":
            rows.append(
                {
                    "animal_id": animal,
                    "condition": "sham",
                    "rotarod_latency_d7_sec": SHAM_ROTAROD_SEC,
                    "mnss_d0": 0,
                    "mnss_d7": 0,
                    "cylinder_asymmetry_d7": 0.05,
                    "scRNA_sample_id": sid,
                    "molecular_timepoint_days": t,
                    "notes": "public_GEO_sham",
                }
            )
        elif cond == "stroke":
            rows.append(
                {
                    "animal_id": animal,
                    "condition": "stroke",
                    "rotarod_latency_d7_sec": _rotarod_proxy(t),
                    "mnss_d0": STROKE_MNSS_D0,
                    "mnss_d7": _mnss_d7_proxy(t),
                    "cylinder_asymmetry_d7": max(0.05, 0.45 - 0.03 * t),
                    "scRNA_sample_id": sid,
                    "molecular_timepoint_days": t,
                    "notes": "public_GEO_literature_kinetic_proxy_NOT_measured_behavior",
                }
            )
    return pd.DataFrame(rows)


def sample_metadata_from_atlas(adata: sc.AnnData, cfg: dict[str, Any]) -> pd.DataFrame:
    datasets = cfg["include_datasets"]
    sub = adata[adata.obs["dataset"].isin(datasets)].copy()
    cols = ["sample_id", "dataset", "condition", "time_days", "age_group"]
    meta = sub.obs[cols].drop_duplicates("sample_id")
    return meta


def build_public_scrna_h5ad(
    atlas_path: Path | None = None,
    out_path: Path | None = None,
) -> sc.AnnData:
    cfg = load_public_config()
    atlas_path = atlas_path or (ROOT / cfg["atlas_h5ad"])
    out_path = out_path or _cohort_paths(load_public_config())[1]
    adata = sc.read_h5ad(atlas_path)
    meta = sample_metadata_from_atlas(adata, cfg)
    keep = meta["sample_id"].astype(str).tolist()
    sub = adata[adata.obs["sample_id"].isin(keep)].copy()
    sub.obs["dataset"] = sub.obs["dataset"].astype(str)
    # Per-sample object for RI (library = pseudo-animal for public data)
    sub.obs["public_cohort"] = True
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub.write_h5ad(out_path)
    return sub


def build_public_cohort_files(
    atlas_path: Path | None = None,
) -> dict[str, Any]:
    cfg = load_public_config()
    adata = build_public_scrna_h5ad(atlas_path=atlas_path)
    meta = sample_metadata_from_atlas(adata, cfg)
    behavior = build_behavior_proxy_table(meta)
    beh_path, h5_path = _cohort_paths(cfg)
    behavior.to_csv(beh_path, index=False)
    stroke = behavior[behavior["condition"] == "stroke"]
    sham = behavior[behavior["condition"] == "sham"]
    return {
        "behavior_csv": str(beh_path),
        "scrna_h5ad": str(h5_path),
        "n_libraries": int(len(behavior)),
        "n_stroke": int(len(stroke)),
        "n_sham": int(len(sham)),
        "behavior_source": cfg["behavior_source"],
        "datasets": cfg["include_datasets"],
        "warning": cfg["interpretation_warning"],
    }
