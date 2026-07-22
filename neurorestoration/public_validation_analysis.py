"""
Scientifically accurate public validation of preregistered Recovery Index.

Does NOT fabricate rotarod/mNSS. Runs:
  - Primary endpoint feasibility audit (expected: not executable on public GEO)
  - Preregistered secondary S1 (RI vs time_days, GSE233813)
  - Preregistered secondary S2 (GSE171393 external cohort)
  - Exploratory pooled RI vs time across atlas stroke libraries
  - Optional GSE275939 SVZ timecourse
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import stats

from .recovery_index import aggregate_animal_ri, compute_recovery_index, config_integrity_hash

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "public_validation"


def _perm_p(x: np.ndarray, y: np.ndarray, n: int = 5000, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    r_obs, _ = stats.spearmanr(x, y)
    cnt = 0
    for _ in range(n):
        r, _ = stats.spearmanr(x, rng.permutation(y))
        if abs(r) >= abs(r_obs):
            cnt += 1
    return (cnt + 1) / (n + 1)


def _ri_timecourse_atlas(atlas_path: Path, dataset: str | None = None) -> dict[str, Any]:
    adata = sc.read_h5ad(atlas_path)
    if dataset:
        adata = adata[adata.obs["dataset"] == dataset].copy()
    if "counts" in adata.layers:
        adata.X = adata.layers["counts"].copy()
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
    elif float(adata.X.max()) > 50:
        pass  # raw counts
    else:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
    adata = compute_recovery_index(adata)
    ri = aggregate_animal_ri(adata)
    meta = adata.obs.drop_duplicates("sample_id").set_index("sample_id")
    ri["time_days"] = meta.loc[ri["sample_id"], "time_days"].values
    ri["condition"] = meta.loc[ri["sample_id"], "condition"].values
    ri["dataset"] = meta.loc[ri["sample_id"], "dataset"].values
    stroke = ri[(ri["condition"] == "stroke") & ri["time_days"].notna() & ri["ri_primary"].notna()]
    if len(stroke) < 3:
        return {"executed": False, "reason": "insufficient stroke libraries", "n": int(len(stroke))}
    r, p = stats.spearmanr(stroke["time_days"].astype(float), stroke["ri_primary"].astype(float))
    return {
        "executed": True,
        "dataset_filter": dataset,
        "n_stroke_libraries": int(len(stroke)),
        "spearman_rho": float(r),
        "p_value": float(p),
        "permutation_p": float(_perm_p(stroke["time_days"].values, stroke["ri_primary"].values)),
        "note": "Calendar time is NOT functional recovery — preregistered secondary S1 when dataset=GSE233813",
    }


def primary_endpoint_audit(cfg: dict) -> dict[str, Any]:
    """Document why OSF primary cannot run on public GEO."""
    rows = []
    for ds in cfg["datasets"]:
        rows.append(
            {
                "id": ds["id"],
                "behavior_in_geo": ds.get("behavior_in_geo", False),
                "role": ds.get("role"),
                "notes": ds.get("notes"),
            }
        )
    return {
        "primary_endpoint_executable_on_public_data": False,
        "reason": cfg.get("primary_endpoint_feasibility"),
        "dataset_audit": rows,
        "recommendation": "Collect de novo in-vivo cohort with blinded rotarod+mNSS or identify future GEO with linked behavior tables",
    }


def run_external_gse171393_ri() -> dict[str, Any]:
    """Secondary S2: RI on external GSE171393 (not NPI)."""
    from .external_cohort import load_external_cohort
    from .recovery_index import aggregate_animal_ri, compute_recovery_index

    try:
        ad = load_external_cohort("GSE171393")
        # load_external_cohort scores NPI; re-score RI only
        ad = compute_recovery_index(ad)
        ri = aggregate_animal_ri(ad)
        sham = ri[ri["sample_id"].str.contains("C", case=False, na=False)]
        stroke = ri[ri["sample_id"].str.contains("M1", case=False, na=False)]
        return {
            "executed": True,
            "cohort": "GSE171393",
            "n_sham_libraries": int(len(sham)),
            "n_stroke_libraries": int(len(stroke)),
            "mean_ri_sham": float(sham["ri_primary"].mean()) if len(sham) else None,
            "mean_ri_stroke": float(stroke["ri_primary"].mean()) if len(stroke) else None,
            "note": "No behavior; preregistered secondary S2 — technical portability only",
        }
    except Exception as exc:
        return {"executed": False, "error": str(exc)}


def run_all(atlas_path: Path | None = None) -> dict[str, Any]:
    cfg_path = ROOT / "config" / "public_validation_datasets.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    atlas_path = atlas_path or (ROOT / "results" / "mouse_atlas" / "mouse_integrated_atlas.h5ad")

    report: dict[str, Any] = {
        "integrity_hash": config_integrity_hash(),
        "osf_doi": "10.17605/OSF.IO/PVHXN",
        "analysis_tier": "public_computational_accurate",
        "primary_endpoint_audit": primary_endpoint_audit(cfg),
    }

    if atlas_path.exists():
        report["secondary_S1_gse233813"] = _ri_timecourse_atlas(atlas_path, "GSE233813")
        report["exploratory_atlas_stroke_ri_vs_time"] = _ri_timecourse_atlas(atlas_path, None)
        report["atlas_stroke_library_summary"] = _library_summary(atlas_path)
    else:
        report["atlas_error"] = f"missing {atlas_path}"

    report["secondary_S2_gse171393"] = run_external_gse171393_ri()

    try:
        from .public_validation_loaders import load_gse275939, score_ri_by_sample

        gse = load_gse275939()
        ri = score_ri_by_sample(gse)
        meta = gse.obs.drop_duplicates("sample_id").set_index("sample_id")
        ri["time_days"] = meta.loc[ri["sample_id"], "time_days"].values
        stroke = ri[ri["time_days"] > 0]
        if len(stroke) >= 3:
            r, p = stats.spearmanr(stroke["time_days"], stroke["ri_primary"])
            report["supplementary_GSE275939_ri_vs_time"] = {
                "executed": True,
                "n": int(len(stroke)),
                "spearman_rho": float(r),
                "p_value": float(p),
                "note": "SVZ microglia/NSPC; exploratory time proxy",
            }
        else:
            report["supplementary_GSE275939_ri_vs_time"] = {"executed": False, "n": int(len(stroke))}
    except FileNotFoundError as exc:
        report["supplementary_GSE275939_ri_vs_time"] = {"executed": False, "error": str(exc)}

    # Attempt primary on public — expect missing behavior file without fabrication
    beh = ROOT / "data" / "prospective_cohort" / "behavior.csv"
    if beh.exists():
        bdf = pd.read_csv(beh)
        if bdf["notes"].astype(str).str.contains("measured_behavior", case=False, na=False).any():
            pass  # future: real behavior
        else:
            report["primary_endpoint_on_public"] = {
                "executed": False,
                "reason": "behavior.csv lacks measured_behavior rows; kinetic proxy excluded from accurate tier",
            }
    else:
        report["primary_endpoint_on_public"] = {"executed": False, "reason": "no behavior.csv"}

    OUT.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, default=str)
    (OUT / "PUBLIC_VALIDATION_ACCURATE_REPORT.json").write_text(text, encoding="utf-8")
    return report


def _library_summary(atlas_path: Path) -> pd.DataFrame:
    adata = sc.read_h5ad(atlas_path, backed="r")
    meta = adata.obs.drop_duplicates("sample_id")
    return (
        meta.groupby(["dataset", "condition"], observed=True)
        .size()
        .reset_index(name="n_libraries")
        .to_dict(orient="records")
    )
