"""Resolve cache/output roots (prefer C: drive on Windows when configured)."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cache_root() -> Path:
    env = os.environ.get("NEURORESTORATION_CACHE_ROOT")
    if env:
        return Path(env)
    cfg_path = ROOT / "config" / "datasets_external_validation.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        win = cfg.get("cache_root_windows")
        if win:
            p = Path(win)
            p.mkdir(parents=True, exist_ok=True)
            return p
    return ROOT / "results" / "npi_validation"


def external_data_root() -> Path:
    return cache_root() / "data"


def fullgene_atlas_cache() -> Path:
    return cache_root() / "mouse_fullgene_npi.h5ad"


def prospective_cohort_dir() -> Path:
    p = cache_root() / "prospective_cohort"
    p.mkdir(parents=True, exist_ok=True)
    return p
