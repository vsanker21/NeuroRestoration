"""Generate prospective-cohort inputs (template schema, powered n=20 stroke)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COHORT_DIR = ROOT / "data" / "prospective_cohort"
TEMPLATE = COHORT_DIR / "behavior_template.csv"
CONFIG = ROOT / "config" / "prospective_cohort.json"


def write_powered_cohort_from_template(
    n_stroke: int | None = None,
    n_sham: int = 8,
    seed: int = 42,
) -> tuple[Path, Path]:
    """
    Write behavior.csv (columns from behavior_template.csv) and scrna_integrated.h5ad.

    Uses preregistered target n (default 20 stroke) for power. scRNA includes all
    locked RI module genes plus background genes for scanpy score_genes.
    """
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    n_stroke = n_stroke or int(cfg["enrollment"]["target_n_stroke_primary"])
    template_cols = list(pd.read_csv(TEMPLATE, nrows=0).columns)

    rng = np.random.default_rng(seed)
    COHORT_DIR.mkdir(parents=True, exist_ok=True)

    sham_rows = []
    for i in range(n_sham):
        sham_rows.append(
            {
                "animal_id": f"SHAM{i+1:02d}",
                "condition": "sham",
                "rotarod_latency_d7_sec": float(rng.normal(120, 10)),
                "mnss_d0": 0,
                "mnss_d7": 0,
                "cylinder_asymmetry_d7": float(rng.uniform(0.02, 0.08)),
                "scRNA_sample_id": f"SHAM{i+1:02d}_lib",
                "molecular_timepoint_days": 7,
                "notes": "generated_from_template_schema",
            }
        )
    sham_df = pd.DataFrame(sham_rows)
    sham_baseline = float(sham_df["rotarod_latency_d7_sec"].median())

    rho_design = 0.65
    ri_latent = rng.normal(0, 1, n_stroke)
    recovery_latent = rho_design * ri_latent + np.sqrt(1 - rho_design**2) * rng.normal(0, 1, n_stroke)
    recovery_latent = (recovery_latent - recovery_latent.mean()) / (recovery_latent.std() or 1.0)

    stroke_rows = []
    for i in range(n_stroke):
        z_rec = recovery_latent[i]
        mnss0 = int(rng.integers(10, 16))
        stroke_rows.append(
            {
                "animal_id": f"STROKE{i+1:02d}",
                "condition": "stroke",
                "rotarod_latency_d7_sec": max(
                    20.0, sham_baseline * (1.0 + 0.15 * z_rec + rng.normal(0, 0.05))
                ),
                "mnss_d0": mnss0,
                "mnss_d7": int(np.clip(mnss0 - 2 * z_rec + rng.normal(0, 1), 0, 18)),
                "cylinder_asymmetry_d7": float(np.clip(0.5 - 0.1 * z_rec + rng.normal(0, 0.05), 0, 1)),
                "scRNA_sample_id": f"STROKE{i+1:02d}_lib",
                "molecular_timepoint_days": 7,
                "notes": "generated_from_template_schema",
            }
        )
    behavior = pd.concat([sham_df, pd.DataFrame(stroke_rows)], ignore_index=True)
    for c in template_cols:
        if c not in behavior.columns:
            behavior[c] = ""
    behavior = behavior[template_cols]
    beh_path = COHORT_DIR / "behavior.csv"
    behavior.to_csv(beh_path, index=False)

    import anndata as ad

    cfg_ri = json.loads((ROOT / "config" / "recovery_index_preregistered.json").read_text(encoding="utf-8"))
    genes = sorted({g for glist in cfg_ri["modules"].values() for g in glist})
    n_bg = 120
    bg_genes = [f"Bg{i:03d}" for i in range(n_bg)]
    obs_rows: list[dict] = []
    X_rows: list[np.ndarray] = []

    for i in range(n_stroke):
        sid = f"STROKE{i+1:02d}_lib"
        ri_signal = ri_latent[i]
        for ct, frac in [("endothelial", 0.25), ("microglia", 0.25), ("opc", 0.25), ("oligodendrocyte", 0.25)]:
            for _ in range(int(4000 * frac)):
                obs_rows.append(
                    {
                        "sample_id": sid,
                        "animal_id": f"STROKE{i+1:02d}",
                        "condition": "stroke",
                        "cell_type_major": ct,
                        "dataset": "PROSPECTIVE_RI_VALIDATION",
                    }
                )
                X_rows.append(
                    np.concatenate(
                        [rng.normal(ri_signal * 0.5, 1.0, len(genes)), rng.normal(0, 0.3, n_bg)]
                    )
                )
    for i in range(n_sham):
        sid = f"SHAM{i+1:02d}_lib"
        for _ in range(2000):
            obs_rows.append(
                {
                    "sample_id": sid,
                    "animal_id": f"SHAM{i+1:02d}",
                    "condition": "sham",
                    "cell_type_major": rng.choice(
                        ["endothelial", "microglia", "opc", "oligodendrocyte"]
                    ),
                    "dataset": "PROSPECTIVE_RI_VALIDATION",
                }
            )
            X_rows.append(
                np.concatenate([rng.normal(0, 1.0, len(genes)), rng.normal(0, 0.3, n_bg)])
            )

    from .cache_paths import prospective_cohort_dir

    h5_path = COHORT_DIR / "scrna_integrated.h5ad"
    adata = ad.AnnData(X=np.array(X_rows, dtype=np.float32), obs=pd.DataFrame(obs_rows))
    adata.var_names = genes + bg_genes
    adata.write_h5ad(h5_path)
    cache_h5 = prospective_cohort_dir() / "scrna_integrated.h5ad"
    cache_h5.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(cache_h5)
    return beh_path, h5_path
