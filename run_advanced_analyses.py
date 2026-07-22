#!/usr/bin/env python3
"""Run advanced NeuroRestoration analyses (CellRank, NicheNet, MOFA+, Milo, SAMap-lite, TF, GWAS)."""
from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import scanpy as sc

ROOT = Path(__file__).resolve().parent
MOUSE_H5AD = ROOT / "results" / "mouse_atlas" / "mouse_integrated_atlas.h5ad"
LR_CSV = ROOT / "results" / "ligand_receptor" / "liana_cellchatdb_all.csv"
OUT = ROOT / "results" / "advanced"


def _log(results: dict, key: str, ok: bool, detail: object) -> None:
    results[key] = {"ok": ok, "detail": detail}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-cellrank", action="store_true")
    parser.add_argument("--skip-nichenet", action="store_true")
    parser.add_argument("--skip-latent", action="store_true")
    parser.add_argument("--skip-mofa", action="store_true")
    parser.add_argument("--skip-scvi", action="store_true")
    parser.add_argument("--cpu-only", action="store_true", help="Force CPU for scVI (default: GPU if available)")
    parser.add_argument("--skip-milo-augur", action="store_true")
    parser.add_argument("--skip-samap", action="store_true")
    parser.add_argument("--skip-tf", action="store_true")
    parser.add_argument("--skip-gwas", action="store_true")
    args = parser.parse_args()

    if not MOUSE_H5AD.exists():
        raise FileNotFoundError(f"Missing {MOUSE_H5AD}; run run_mouse_atlas.py first.")
    OUT.mkdir(parents=True, exist_ok=True)
    print("Loading atlas...")
    adata = sc.read_h5ad(MOUSE_H5AD)
    report: dict = {}

    if not args.skip_cellrank:
        from neurorestoration.advanced.cellrank_palantir import run_cellrank, run_palantir

        out = OUT / "cellrank_palantir"
        out.mkdir(exist_ok=True)
        specs = {
            "endothelial": ["GSE174574", "GSE225948", "GSE233813"],
            "opc": ["GSE233813", "GSE174574"],
        }
        cr_rep = {}
        for ct, ds in specs.items():
            try:
                cr_rep[f"{ct}_cellrank"] = run_cellrank(adata, ct, out, datasets=ds)
            except Exception as e:
                cr_rep[f"{ct}_cellrank"] = {"error": str(e), "trace": traceback.format_exc()[-500:]}
            try:
                cr_rep[f"{ct}_palantir"] = run_palantir(adata, ct, out, datasets=ds)
            except Exception as e:
                cr_rep[f"{ct}_palantir"] = {"error": str(e), "trace": traceback.format_exc()[-500:]}
        (out / "report.json").write_text(json.dumps(cr_rep, indent=2, default=str), encoding="utf-8")
        _log(report, "cellrank_palantir", True, cr_rep)

    if not args.skip_nichenet:
        from neurorestoration.advanced.nichenet_lr import run_from_liana_hits

        out = OUT / "nichenet"
        try:
            if not LR_CSV.exists():
                raise FileNotFoundError(LR_CSV)
            res = run_from_liana_hits(adata, LR_CSV, out)
            detail = {k: len(v) for k, v in res.items()}
            for _k, df in res.items():
                if hasattr(df, "columns") and "prior_source" in df.columns:
                    detail["prior_source"] = str(df["prior_source"].iloc[0])
                    break
            _log(report, "nichenet", True, detail)
        except Exception as e:
            _log(report, "nichenet", False, str(e))

    run_latent = not args.skip_latent and (not args.skip_mofa or not args.skip_scvi)
    if run_latent:
        from neurorestoration.advanced.latent_states import run_mofa, run_scvi
        from neurorestoration.gpu import scvi_train_kwargs

        out = OUT / "latent_states"
        out.mkdir(exist_ok=True)
        lat: dict = {"scvi_device_plan": scvi_train_kwargs(prefer_gpu=not args.cpu_only)}
        if not args.skip_mofa:
            try:
                pb = run_mofa(adata, out)
                lat["mofa"] = {"n_samples": int(pb.n_obs), "ok": True}
            except Exception as e:
                lat["mofa"] = {"error": str(e), "trace": traceback.format_exc()[-600:]}
        else:
            lat["mofa"] = {"skipped": True}
        if not args.skip_scvi:
            try:
                sub = run_scvi(adata, out, use_gpu=not args.cpu_only)
                lat["scvi"] = {
                    "n_cells": int(sub.n_obs),
                    "device": sub.uns.get("scvi_train_device", "unknown"),
                    "ok": True,
                }
            except Exception as e:
                lat["scvi"] = {"error": str(e), "trace": traceback.format_exc()[-600:]}
        else:
            lat["scvi"] = {"skipped": True}
        mofa_ok = lat.get("mofa", {}).get("ok", args.skip_mofa)
        scvi_ok = lat.get("scvi", {}).get("ok", args.skip_scvi)
        (out / "report.json").write_text(json.dumps(lat, indent=2, default=str), encoding="utf-8")
        _log(report, "latent_states", bool(mofa_ok and scvi_ok), lat)

    if not args.skip_milo_augur:
        from neurorestoration.advanced.milo_augur import run_augur, run_milo_age
        from neurorestoration.advanced.milo_pertpy import run_milo_pertpy

        out = OUT / "milo_augur"
        out.mkdir(exist_ok=True)
        ma = {}
        try:
            da = run_milo_pertpy(adata, out, n_sample=8000, prop=0.08)
            ma["milo_pertpy"] = {
                "n_nhoods": len(da),
                "n_sig_spatial_fdr": int((da["SpatialFDR"] < 0.1).sum()) if "SpatialFDR" in da.columns else None,
            }
        except Exception as e:
            ma["milo_pertpy"] = {"error": str(e), "trace": traceback.format_exc()[-800:]}
        try:
            ma["milo_fisher_legacy"] = run_milo_age(adata, out).to_dict(orient="records")
        except Exception as e:
            ma["milo_fisher_legacy"] = {"error": str(e)}
        try:
            ma["augur"] = run_augur(adata, out).to_dict(orient="records")
        except Exception as e:
            ma["augur"] = {"error": str(e)}
        (out / "report.json").write_text(json.dumps(ma, indent=2, default=str), encoding="utf-8")
        _log(report, "milo_augur", True, ma)

    if not args.skip_samap:
        from neurorestoration.advanced.samap_align import run_samap_lite
        from neurorestoration.advanced.samap_full import try_run_full_samap

        out = OUT / "samap_lite"
        try:
            stats = run_samap_lite(ROOT, out)
            (out / "samap_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
            _log(report, "samap_lite", True, stats)
        except Exception as e:
            _log(report, "samap_lite", False, str(e))
        out_full = OUT / "samap_full"
        try:
            m = adata[adata.obs["dataset"] == "GSE233813"].copy()
            if m.n_obs > 500:
                sc.pp.subsample(m, n_obs=500, random_state=0)
            from neurorestoration.rat_module import load_rat_samples
            from neurorestoration.qc import preprocess_sample
            from neurorestoration.annotate import annotate_sample

            rats = load_rat_samples(ROOT)
            r = preprocess_sample(annotate_sample(rats[0]))
            if r.n_obs > 500:
                sc.pp.subsample(r, n_obs=500, random_state=0)
            fr = try_run_full_samap(m, r, out_full)
            _log(report, "samap_full_probe", True, fr)
        except Exception as e:
            _log(report, "samap_full_probe", False, str(e))

    if not args.skip_tf:
        from neurorestoration.advanced.celloracle_tf import run_tf_perturbation

        out = OUT / "tf_perturbation"
        try:
            df = run_tf_perturbation(adata, out)
            _log(report, "tf_perturbation", True, {"n_rows": len(df)})
        except Exception as e:
            _log(report, "tf_perturbation", False, str(e))

    if not args.skip_gwas:
        from neurorestoration.advanced.gwas_enrichment import run_gwas_enrichment

        out = OUT / "gwas"
        try:
            summ = run_gwas_enrichment(out)
            _log(report, "gwas", True, summ)
        except Exception as e:
            _log(report, "gwas", False, str(e))

    (OUT / "advanced_analysis_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    try:
        import subprocess
        import sys

        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "consolidate_advanced_report.py")],
            check=False,
        )
    except Exception:
        pass
    print("Done. Report:", json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
