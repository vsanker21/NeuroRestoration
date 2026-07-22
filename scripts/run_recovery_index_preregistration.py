#!/usr/bin/env python3
"""
Execute preregistered Recovery Index prep:
  - integrity hash
  - power analysis table
  - exploratory secondary analyses on public data (NOT primary endpoint)
  - experimental design template
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import scanpy as sc
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurorestoration.cache_paths import cache_root
from neurorestoration.recovery_index import (
    aggregate_animal_ri,
    compute_recovery_index,
    config_integrity_hash,
    load_recovery_index_config,
)
from neurorestoration.recovery_index_power import build_power_table, monte_carlo_power

OUT = cache_root() / "recovery_index_preregistration"
OUT.mkdir(parents=True, exist_ok=True)
PROJ_OUT = ROOT / "results" / "recovery_index_preregistration"
PROJ_OUT.mkdir(parents=True, exist_ok=True)


def _exploratory_time_proxy_gse233813() -> dict:
    """Secondary S1: RI vs time_days (NOT functional recovery)."""
    atlas = sc.read_h5ad(ROOT / "results" / "mouse_atlas" / "mouse_integrated_atlas.h5ad")
    sub = atlas[atlas.obs["dataset"] == "GSE233813"].copy()
    if "counts" in sub.layers:
        sub.X = sub.layers["counts"].copy()
    sc.pp.normalize_total(sub, target_sum=1e4)
    sc.pp.log1p(sub)
    sub = compute_recovery_index(sub)
    animal = aggregate_animal_ri(sub)
    meta = sub.obs.drop_duplicates("sample_id").set_index("sample_id")
    animal["time_days"] = meta.loc[animal["sample_id"], "time_days"].values
    animal["condition"] = meta.loc[animal["sample_id"], "condition"].values
    stroke = animal[animal["condition"] == "stroke"].copy()
    stroke["time_days"] = pd.to_numeric(stroke["time_days"], errors="coerce")
    m = stroke["time_days"].notna() & stroke["ri_primary"].notna()
    if m.sum() < 3:
        return {"error": "too few stroke libraries", "n": int(m.sum())}
    r, p = stats.spearmanr(stroke.loc[m, "ri_primary"], stroke.loc[m, "time_days"])
    return {
        "cohort": "GSE233813",
        "note": "Calendar time is NOT functional recovery — secondary exploratory only",
        "underpowered": bool(m.sum() < 8),
        "n_libraries": int(m.sum()),
        "spearman_ri_vs_time_days": float(r),
        "p_value": float(p),
    }


def main() -> None:
    cfg = load_recovery_index_config()
    integrity = config_integrity_hash(cfg)

    power_df = build_power_table(
        effect_sizes=cfg["primary_analysis"]["power"]["effect_sizes_to_plan"] + [0.4, 0.8],
        alpha=cfg["primary_analysis"]["statistical_test"]["alpha"],
        target_power=cfg["primary_analysis"]["power"]["target_power"],
        n_grid=[6, 8, 10, 12, 14, 16, 20],
    )
    power_df.to_csv(OUT / "power_analysis.csv", index=False)
    power_df.to_csv(PROJ_OUT / "power_analysis.csv", index=False)

    mc_rows = []
    for n in [8, 10, 12, 14, 16, 20]:
        for rho in [0.5, 0.6, 0.7]:
            mc_rows.append(monte_carlo_power(n, rho, n_sim=3000))
    mc_df = pd.DataFrame(mc_rows)
    mc_df.to_csv(OUT / "power_monte_carlo.csv", index=False)
    mc_df.to_csv(PROJ_OUT / "power_monte_carlo.csv", index=False)

    # Recommended n from rho=0.6
    n_rec = int(power_df.loc[power_df["target_spearman_rho"] == 0.6, "n_animals_required_approx"].iloc[0])

    design = pd.DataFrame(
        [
            {
                "parameter": "primary_endpoint",
                "value": "Spearman RI vs composite_recovery_score per animal",
            },
            {"parameter": "alpha", "value": cfg["primary_analysis"]["statistical_test"]["alpha"]},
            {"parameter": "target_power", "value": cfg["primary_analysis"]["power"]["target_power"]},
            {"parameter": "recommended_n_animals_total", "value": n_rec},
            {"parameter": "recommended_n_per_arm_with_dropout", "value": int(n_rec * 1.15 // 2)},
            {"parameter": "groups", "value": "sham + stroke (primary contrast uses continuous recovery score)"},
            {"parameter": "behavior_assays", "value": "rotarod, mNSS, optional cylinder test"},
            {"parameter": "molecular_timepoint_days", "value": "7 (acceptable 5–10)"},
            {"parameter": "scRNA_minimum_cells_per_animal", "value": 3000},
            {"parameter": "integrity_hash", "value": integrity},
        ]
    )
    design.to_csv(OUT / "experimental_design_template.csv", index=False)
    design.to_csv(PROJ_OUT / "experimental_design_template.csv", index=False)

    secondary = {"S1_gse233813_time_proxy": _exploratory_time_proxy_gse233813()}

    # External GSE171393 if scored object exists
    ext_h5 = cache_root() / "external_cohort" / "GSE171393_npi_scored.h5ad"
    if ext_h5.exists():
        ext = sc.read_h5ad(ext_h5)
        if "RI" not in ext.obs.columns:
            ext = compute_recovery_index(ext)
        animal_ext = aggregate_animal_ri(ext)
        sham = animal_ext[animal_ext["sample_id"].str.contains("C", case=False, na=False)]
        stroke = animal_ext[animal_ext["sample_id"].str.contains("M1", case=False, na=False)]
        secondary["S2_gse171393"] = {
            "note": "No behavior; sham C1/C2 vs stroke M1 only",
            "mean_ri_sham": float(sham["ri_primary"].mean()) if len(sham) else None,
            "mean_ri_stroke": float(stroke["ri_primary"].mean()) if len(stroke) else None,
        }

    report = {
        "recovery_index_integrity_sha256": integrity,
        "locked_config": str(ROOT / "config" / "recovery_index_preregistered.json"),
        "primary_endpoint": cfg["primary_analysis"],
        "recommended_n_animals_for_rho_0.6": n_rec,
        "power_analysis_path": str(OUT / "power_analysis.csv"),
        "secondary_exploratory_only": secondary,
        "warning": "Public GEO lacks behavior scores. Primary endpoint MUST be tested on new in-vivo cohort.",
    }
    text = json.dumps(report, indent=2)
    (OUT / "preregistration_execution_report.json").write_text(text, encoding="utf-8")
    (PROJ_OUT / "preregistration_execution_report.json").write_text(text, encoding="utf-8")

    print(text)
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
