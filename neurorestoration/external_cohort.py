"""Load and annotate external-validation GEO cohorts (not in integrative atlas)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import scanpy as sc
from anndata import AnnData

from .annotate import annotate_sample
from .cache_paths import external_data_root
from .loaders import _read_10x_mtx, discover_10x_samples
from .npi import compute_npi
from .qc import preprocess_sample

ROOT = Path(__file__).resolve().parents[1]


def load_external_config() -> dict[str, Any]:
    path = ROOT / "config" / "datasets_external_validation.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_gse171393_sample(name: str, cfg: dict[str, Any]) -> dict[str, Any]:
    low = name.lower()
    condition = "unknown"
    # GEO flat names: GSM5224821_C1 / _C2 = control; _M1 / _M2 = 2VO ischemia (PMID 38180614)
    if re.search(r"[_-]c\d", low) or low.endswith("_c1") or low.endswith("_c2"):
        condition = "sham"
    elif re.search(r"[_-]m\d", low) or low.endswith("_m1") or low.endswith("_m2"):
        condition = "stroke"
    else:
        cond_map = cfg.get("parse", {}).get("condition", {})
        for key, val in cond_map.items():
            if key in low:
                condition = val
                break
    return {
        "condition": condition,
        "time_days": np.nan,
        "age_group": cfg.get("default_age_group", "adult"),
        "stroke_model": cfg.get("model", "2VO"),
        "tissue": cfg.get("tissue", "hippocampus"),
    }


def _resolve_extract_dir(cohort: dict[str, Any]) -> tuple[Path, Path]:
    """Return (load_root, extract_dir). Prefer path that contains 10x samples."""
    rel = cohort["path"]
    candidates = [
        (external_data_root(), (external_data_root() / rel).resolve()),
        (ROOT, (ROOT / rel).resolve()),
        (cache_root_from_config(), (cache_root_from_config() / rel).resolve()),
    ]

    def _has_samples(extract: Path) -> bool:
        return bool(extract.exists() and discover_10x_samples(extract))

    for load_root, extract in candidates:
        if _has_samples(extract):
            return load_root, extract
    # fallback: first existing dir
    for load_root, extract in candidates:
        if extract.exists():
            return load_root, extract
    return ROOT, (ROOT / rel).resolve()


def cache_root_from_config() -> Path:
    from .cache_paths import cache_root

    return cache_root()


def load_external_cohort(cohort_id: str = "GSE171393") -> AnnData:
    """Load, QC, annotate, and score NPI on one external cohort (no Harmony integration)."""
    cfg_all = load_external_config()
    cohort = next(c for c in cfg_all["cohorts"] if c["id"] == cohort_id)
    load_root, extract = _resolve_extract_dir(cohort)

    if cohort["format"] != "10x_mtx":
        raise ValueError(f"Unsupported format {cohort['format']}")

    adatas: list[AnnData] = []
    skipped: list[str] = []
    for prefix in discover_10x_samples(extract):
        name = Path(prefix).name
        try:
            adata = _read_10x_mtx(Path(prefix))
        except (OSError, EOFError) as exc:
            skipped.append(f"{name}:{exc}")
            continue
        meta = _parse_gse171393_sample(name, cohort) if cohort_id == "GSE171393" else {}
        for k, v in meta.items():
            adata.obs[k] = v
        adata.obs["sample_id"] = name
        adata.obs["gsm"] = name.split("_")[0] if name.startswith("GSM") else name
        adata.obs["dataset"] = cohort_id
        adata.obs["study_role"] = cohort.get("role", "external_validation_only")
        adatas.append(adata)

    if not adatas:
        raise FileNotFoundError(f"No 10x samples under {extract}; skipped={skipped}")
    if skipped:
        import warnings

        warnings.warn(f"Skipped corrupt/incomplete 10x libraries: {skipped}")

    import neurorestoration.annotate as ann_mod

    ann_mod._DATASET_CELL_TYPES[cohort_id] = [
        "neuron",
        "astrocyte",
        "opc",
        "oligodendrocyte",
        "microglia",
        "endothelial",
        "macrophage",
        "pericyte",
    ]

    processed: list[AnnData] = []
    for ad in adatas:
        if str(ad.obs["condition"].iloc[0]) == "unknown":
            continue
        ad = preprocess_sample(ad)
        if ad.n_obs < 100:
            continue
        ad.layers["counts"] = ad.X.copy()
        sc.pp.normalize_total(ad, target_sum=1e4)
        sc.pp.log1p(ad)
        annotate_sample(ad)
        processed.append(ad)

    if not processed:
        raise ValueError(f"No valid samples after QC for {cohort_id}")

    adata = sc.concat(processed, join="inner", label="ext_index", index_unique="-")
    adata = compute_npi(adata)
    return adata
