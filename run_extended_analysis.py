#!/usr/bin/env python3
"""
Extended NeuroRestoration analyses:
  1. Ligand–receptor (LIANA + CellChatDB)
  2. OPC / endothelial diffusion pseudotime
  3. Rat glial module (GSE250245) + cross-species comparison
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import scanpy as sc

from neurorestoration.lr_analysis import (
    extract_liana_results,
    highlight_neurorestoration_lr,
    plot_focus_lr_dotplot,
    plot_lr_chord_summary,
    run_cellchatdb_liana,
)
from neurorestoration.lr_plots import plot_cellchat_circle_from_counts
from neurorestoration.pseudotime import (
    plot_age_stratified_ec,
    plot_pseudotime,
    pseudotime_npi_correlation,
    run_age_stratified_ec_pseudotime,
    run_lineage_pseudotime,
)
from neurorestoration.rat_module import (
    build_rat_atlas,
    cross_species_module_comparison,
    load_rat_samples,
    plot_cross_species_heatmap,
    plot_cross_species_modules,
)

ROOT = Path(__file__).resolve().parent
MOUSE_H5AD = ROOT / "results" / "mouse_atlas" / "mouse_integrated_atlas.h5ad"
OUT_LR = ROOT / "results" / "ligand_receptor"
OUT_PT = ROOT / "results" / "pseudotime"
OUT_PT_AGE = OUT_PT / "age_stratified_ec"
OUT_RAT = ROOT / "results" / "rat_glial"
OUT_XS = ROOT / "results" / "cross_species"


def run_lr(adata, n_perms: int = 100) -> None:
    OUT_LR.mkdir(parents=True, exist_ok=True)
    print("LIANA rank_aggregate (CellChatDB / mouse resource)...")
    lr_adata = run_cellchatdb_liana(adata, resource_name="mouseconsensus", n_perms=n_perms)
    df = extract_liana_results(lr_adata)
    df = highlight_neurorestoration_lr(df)
    df.to_csv(OUT_LR / "liana_cellchatdb_all.csv", index=False)
    focus = df[df["neurorestoration_axis"]].copy() if "neurorestoration_axis" in df.columns else df.head(200)
    focus.to_csv(OUT_LR / "liana_neurorestoration_focus.csv", index=False)
    plot_lr_chord_summary(df, OUT_LR / "figures" / "lr_top_heatmap.png")
    plot_focus_lr_dotplot(df, OUT_LR / "figures" / "lr_neurorestoration_dotplot.png")
    plot_cellchat_circle_from_counts(adata, df, OUT_LR / "figures")
    meta = {
        "method": "LIANA rank_aggregate (aggregate_rank)",
        "resource": "mouseconsensus via liana (CellChatDB + mouse LR databases)",
        "note": "CellChat R package equivalent; stratified subsample per cell type",
        "n_interactions": int(len(df)),
        "n_focus": int(len(focus)),
    }
    (OUT_LR / "lr_provenance.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("LR done:", meta)


def run_pseudotime(adata) -> None:
    OUT_PT.mkdir(parents=True, exist_ok=True)
    (OUT_PT / "figures").mkdir(exist_ok=True)
    specs = {
        "endothelial": {
            "datasets": ["GSE174574", "GSE225948", "GSE233813"],
            "rationale": "Vascular remodeling / angiogenic EC trajectories across acute and age cohorts",
        },
        "opc": {
            "datasets": ["GSE233813", "GSE174574"],
            "rationale": "Remyelinating OPC trajectory on glial + whole-tissue sn/scRNA-seq",
        },
    }
    report = {}
    for ct, info in specs.items():
        print(f"Pseudotime: {ct}...")
        try:
            sub = run_lineage_pseudotime(adata, ct, datasets=info["datasets"])
            sub.write_h5ad(OUT_PT / f"{ct}_pseudotime.h5ad")
            plot_pseudotime(sub, OUT_PT / "figures" / f"{ct}_pseudotime_umap.png")
            stats = pseudotime_npi_correlation(sub)
            stats["rationale"] = info["rationale"]
            stats["n_cells"] = int(sub.n_obs)
            report[ct] = stats
        except Exception as e:
            report[ct] = {"error": str(e)}
    (OUT_PT / "pseudotime_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Pseudotime done:", report)

    print("Age-stratified EC pseudotime (GSE225948 young vs aged)...")
    try:
        sub_age, by_age, age_stats = run_age_stratified_ec_pseudotime(adata)
        OUT_PT_AGE.mkdir(parents=True, exist_ok=True)
        sub_age.write_h5ad(OUT_PT_AGE / "gse225948_ec_age_pseudotime.h5ad")
        for age, ag in by_age.items():
            ag.write_h5ad(OUT_PT_AGE / f"gse225948_ec_{age}_pseudotime.h5ad")
        plot_age_stratified_ec(sub_age, by_age, OUT_PT_AGE)
        (OUT_PT_AGE / "age_stratified_ec_report.json").write_text(
            json.dumps(age_stats, indent=2), encoding="utf-8"
        )
        report["gse225948_ec_age_stratified"] = age_stats
        (OUT_PT / "pseudotime_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    except Exception as e:
        print("Age-stratified EC pseudotime skipped:", e)


def run_rat_and_cross_species(mouse_atlas) -> None:
    OUT_RAT.mkdir(parents=True, exist_ok=True)
    OUT_XS.mkdir(parents=True, exist_ok=True)
    (OUT_RAT / "figures").mkdir(exist_ok=True)
    (OUT_XS / "figures").mkdir(exist_ok=True)
    print("Loading rat GSE250245...")
    rat_samples = load_rat_samples()
    print(f"  {len(rat_samples)} samples")
    rat_atlas = build_rat_atlas(rat_samples)
    rat_atlas.write_h5ad(OUT_RAT / "rat_glial_atlas.h5ad")
    sc.pl.umap(rat_atlas, color=["condition", "stroke_grade", "hemisphere", "cell_type_major", "NPI"], show=False)
    import matplotlib.pyplot as plt

    plt.savefig(OUT_RAT / "figures" / "rat_umap_overview.png", bbox_inches="tight", dpi=150)
    plt.close()

    print("Cross-species module comparison (mouse GSE233813 vs rat)...")
    summary, stats = cross_species_module_comparison(mouse_atlas, rat_atlas)
    summary.to_csv(OUT_XS / "cross_species_module_scores.csv", index=False)
    (OUT_XS / "ortholog_overlap.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    plot_cross_species_modules(summary, OUT_XS / "figures" / "cross_species_modules_bar.png")
    plot_cross_species_heatmap(summary, OUT_XS / "figures" / "cross_species_modules_heatmap.png")
    print("Rat / cross-species done. Ortholog overlap:", stats)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-lr", action="store_true")
    parser.add_argument("--skip-pseudotime", action="store_true")
    parser.add_argument("--skip-rat", action="store_true")
    parser.add_argument("--lr-perms", type=int, default=100)
    args = parser.parse_args()

    if not MOUSE_H5AD.exists():
        raise FileNotFoundError(f"Run run_mouse_atlas.py first: {MOUSE_H5AD}")
    print("Loading mouse atlas...")
    adata = sc.read_h5ad(MOUSE_H5AD)

    if not args.skip_lr:
        (OUT_LR / "figures").mkdir(parents=True, exist_ok=True)
        run_lr(adata, n_perms=args.lr_perms)
    if not args.skip_pseudotime:
        run_pseudotime(adata)
    if not args.skip_rat:
        run_rat_and_cross_species(adata)

    provenance = {
        "ligand_receptor": "LIANA rank_aggregate + mouseconsensus (CellChatDB-equivalent)",
        "pseudotime": "Scanpy diffusion pseudotime; root = sham/earliest time",
        "rat_cohort": "GSE250245 48h pMCAO glial snRNA-seq",
        "cross_species": "Mouse GSE233813 glial timecourse vs rat module scores (symbol orthologs)",
    }
    (ROOT / "results" / "extended_analysis_provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    print("Extended analysis complete.")


if __name__ == "__main__":
    main()
