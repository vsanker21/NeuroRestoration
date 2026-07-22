#!/usr/bin/env python3
"""Merge per-module advanced outputs into results/advanced/advanced_analysis_report.json."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADV = ROOT / "results" / "advanced"


def _load_json(path: Path) -> dict | list | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _ok(detail: object, error_keys: tuple[str, ...] = ("error",)) -> bool:
    if detail is None:
        return False
    if isinstance(detail, dict):
        return not any(detail.get(k) for k in error_keys)
    return True


def main() -> None:
    report: dict = {}

    cr = _load_json(ADV / "cellrank_palantir" / "report.json")
    if cr:
        cr_ok = all(
            not (isinstance(cr.get(k), dict) and cr[k].get("error"))
            for k in ("endothelial_cellrank", "opc_cellrank")
        )
        report["cellrank_palantir"] = {"ok": cr_ok, "detail": cr}

    lat = _load_json(ADV / "latent_states" / "report.json")
    if lat:
        mofa_ok = lat.get("mofa", {}).get("ok", False) if isinstance(lat.get("mofa"), dict) else False
        scvi_ok = lat.get("scvi", {}).get("ok", False) if isinstance(lat.get("scvi"), dict) else False
        report["latent_states"] = {"ok": mofa_ok and scvi_ok, "detail": lat}

    nn_micro = ADV / "nichenet" / "nichenet_microglia_to_endothelial.csv"
    nn_astro = ADV / "nichenet" / "nichenet_astrocyte_to_opc.csv"
    if nn_micro.exists():
        report["nichenet"] = {
            "ok": nn_micro.exists() and nn_astro.exists(),
            "detail": {
                "microglia_to_endothelial": int(nn_micro.stat().st_size > 0),
                "astrocyte_to_opc": int(nn_astro.exists()),
                "prior": str(ROOT / "data" / "nichenet_prior" / "ligand_target_matrix_mouse.parquet"),
            },
        }

    ma = _load_json(ADV / "milo_augur" / "report.json")
    if ma:
        pertpy_ok = isinstance(ma.get("milo_pertpy"), dict) and "error" not in ma["milo_pertpy"]
        report["milo_augur"] = {"ok": pertpy_ok, "detail": ma}

    samap_lite = _load_json(ADV / "samap_lite" / "samap_stats.json")
    if samap_lite:
        report["samap_lite"] = {"ok": True, "detail": samap_lite}

    samap_full = _load_json(ADV / "samap_full" / "samap_full_report.json")
    if samap_full:
        report["samap_full"] = {
            "ok": samap_full.get("status") == "samap_full_complete",
            "detail": samap_full,
        }
    samap_probe = _load_json(ADV / "samap_full" / "samap_full_status.json")
    if samap_probe:
        report["samap_full_probe"] = {
            "ok": samap_probe.get("status") in ("samap_importable", "samap_full_complete"),
            "detail": samap_probe,
        }

    co_grn = _load_json(ADV / "celloracle_grn" / "celloracle_grn_report.json")
    if co_grn:
        report["celloracle_grn"] = {"ok": co_grn.get("status") == "ok", "detail": co_grn}

    co = _load_json(ADV / "tf_perturbation" / "celloracle_import_status.json")
    tf_csv = ADV / "tf_perturbation" / "tf_perturbation_effects.csv"
    if tf_csv.exists():
        report["tf_perturbation"] = {
            "ok": True,
            "detail": {
                "n_rows": sum(1 for _ in tf_csv.open(encoding="utf-8")) - 1,
                "celloracle": co,
                "implemented": "decoupler DoRothEA ULM + in silico knockdown",
            },
        }

    gwas = _load_json(ADV / "gwas" / "gwas_summary.json")
    if gwas:
        report["gwas"] = {"ok": True, "detail": gwas}

    wsl = _load_json(ADV / "conda_wsl_verify.json")
    if wsl:
        report["conda_wsl"] = {"ok": True, "detail": wsl}

    summary = {
        "modules": len(report),
        "all_ok": all(v.get("ok") for v in report.values() if isinstance(v, dict)),
        "report": report,
    }
    (ADV / "advanced_analysis_report.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
