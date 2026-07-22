#!/usr/bin/env python3
"""
Run the mouse integrative neurorestoration atlas pipeline.

Design (per project outline + data acquisition report):
  - GSE174574: acute whole-brain landscape (24 h)
  - GSE233813: glial snRNA timecourse (sham, d1, d3, d7)
  - GSE225948 brain: young vs aged immune/endothelial (substitute Jin/Li axes)
  - Harmony integration on dataset batch
  - NPI scoring with cell-type-specific module weights
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import scanpy as sc

from neurorestoration.annotate import annotate_sample
from neurorestoration.compare import export_comparison_tables, plot_npi_by_age_time
from neurorestoration.integrate import integrate_atlas
from neurorestoration.loaders import load_all_mouse_samples
from neurorestoration.npi import compute_npi
from neurorestoration.qc import preprocess_sample

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "mouse_atlas"


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroRestoration mouse atlas pipeline")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit samples per dataset (debug)")
    parser.add_argument("--resolution", type=float, default=0.8)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    sc.settings.figdir = OUT / "figures"
    sc.settings.figdir.mkdir(parents=True, exist_ok=True)
    sc.settings.set_figure_params(dpi=120, facecolor="white")

    print("Loading samples...")
    adatas = load_all_mouse_samples()
    if args.max_samples:
        adatas = adatas[: args.max_samples]

    print(f"Loaded {len(adatas)} samples; running QC...")
    processed = []
    qc_stats = []
    for ad in adatas:
        n0 = ad.n_obs
        ad = preprocess_sample(ad)
        qc_stats.append(
            {
                "sample_id": ad.obs["sample_id"].iloc[0],
                "dataset": ad.obs["dataset"].iloc[0],
                "cells_before": n0,
                "cells_after": ad.n_obs,
            }
        )
        if ad.n_obs >= 100:
            ad = annotate_sample(ad)
            processed.append(ad)
        print(f"  {ad.obs['dataset'].iloc[0]} | {ad.obs['sample_id'].iloc[0]}: {n0} -> {ad.n_obs} cells")

    Path(OUT / "qc_stats.json").write_text(json.dumps(qc_stats, indent=2), encoding="utf-8")

    print("Integrating with Harmony...")
    atlas = integrate_atlas(processed)
    atlas = compute_npi(atlas)

    print("Saving atlas...")
    atlas.write_h5ad(OUT / "mouse_integrated_atlas.h5ad")
    atlas.obs.to_csv(OUT / "cell_metadata.csv")

    print("Writing summary outputs...")
    sc.pl.umap(atlas, color=["dataset", "condition", "age_group", "time_days", "cell_type_major", "NPI"], wspace=0.4, show=False)
    plt.savefig(OUT / "figures" / "umap_overview.png", bbox_inches="tight", dpi=150)
    plt.close()

    export_comparison_tables(atlas, OUT / "tables")
    plot_npi_by_age_time(atlas, OUT / "figures")

    # Atlas provenance summary
    note = {
        "integrative_atlas": "GSE174574 + GSE233813 + GSE225948 (brain only)",
        "substitutes": "GSE225948 replaces Jin PNAS 2023 and Li 2022 (no public raw counts)",
        "integration": "Harmony on dataset batch, 3000 HVGs",
        "NPI": "Weighted module scores (angiogenesis, remyelination, axon/synaptic, pro-repair immune)",
        "cells": int(atlas.n_obs),
        "genes": int(atlas.n_vars),
    }
    Path(OUT / "atlas_provenance.json").write_text(json.dumps(note, indent=2), encoding="utf-8")
    print("Done.", json.dumps(note, indent=2))


if __name__ == "__main__":
    main()
