"""Evaluate computational primary endpoints CP1–CP4 (OSF addendum tier)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "computational_primary"
CFG_PATH = ROOT / "config" / "computational_primary_endpoints.json"


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _evaluate_cp1(cfg: dict[str, Any], ri_val: dict[str, Any]) -> dict[str, Any]:
    ep = cfg["endpoints"]["CP1"]
    criteria = ep["criteria"]
    cov = ri_val.get("module_coverage_GSE171393", {}).get("modules", {})
    if not cov:
        return {"endpoint": "CP1", "executed": False, "passed": False, "reason": "missing module_coverage_GSE171393"}
    checks: dict[str, Any] = {}
    passed = True
    for mod, frac_key in [
        ("vascular_repair", "vascular_repair_min_fraction"),
        ("oligodendrocyte_lineage", "oligodendrocyte_lineage_min_fraction"),
        ("prorepair_immune", "prorepair_immune_min_fraction"),
        ("anti_inflammatory", "anti_inflammatory_min_fraction"),
    ]:
        m = cov.get(mod, {})
        fraction = float(m.get("fraction", 0))
        threshold = float(criteria[frac_key])
        ok = fraction >= threshold
        checks[mod] = {
            "n_present": m.get("n_present"),
            "n_total": m.get("n_total"),
            "fraction": fraction,
            "threshold": threshold,
            "passed": ok,
        }
        passed = passed and ok
    return {
        "endpoint": "CP1",
        "executed": True,
        "passed": passed,
        "cohort": ep["cohort"],
        "checks": checks,
        "claim_limit": ep["claim_limit"],
    }


def _evaluate_cp2(cfg: dict[str, Any], bulk: dict[str, Any]) -> dict[str, Any]:
    ep = cfg["endpoints"]["CP2"]
    test = bulk.get("imm2_stroke_vs_ctrl_ri_bulk", {})
    if not test or test.get("error"):
        return {
            "endpoint": "CP2",
            "executed": False,
            "passed": False,
            "reason": test.get("error", "GSE208605 bulk analysis not run"),
        }
    p = float(test.get("p_value", 1.0))
    alpha = float(ep["alpha"])
    passed = p < alpha
    return {
        "endpoint": "CP2",
        "executed": True,
        "passed": passed,
        "p_value": p,
        "alpha": alpha,
        "mean_stroke": test.get("mean_a"),
        "mean_ctrl": test.get("mean_b"),
        "n_stroke": test.get("n_a"),
        "n_ctrl": test.get("n_b"),
        "claim_limit": ep["claim_limit"],
    }


def _evaluate_cp3(cfg: dict[str, Any], pub: dict[str, Any]) -> dict[str, Any]:
    ep = cfg["endpoints"]["CP3"]
    exp = pub.get("exploratory_atlas_stroke_ri_vs_time", {})
    if not exp.get("executed"):
        return {"endpoint": "CP3", "executed": False, "passed": False, "reason": exp.get("reason", "atlas missing")}
    p = float(exp.get("p_value", 1.0))
    alpha = float(ep["alpha"])
    # Null hypothesis: not significant at alpha
    passed = p >= alpha if ep.get("expect_not_significant") else p < alpha
    return {
        "endpoint": "CP3",
        "executed": True,
        "passed": passed,
        "spearman_rho": exp.get("spearman_rho"),
        "p_value": p,
        "alpha": alpha,
        "n_stroke_libraries": exp.get("n_stroke_libraries"),
        "interpretation": "null_on_time_proxy" if p >= alpha else "unexpected_significant_time_association",
        "claim_limit": ep["claim_limit"],
    }


def _evaluate_cp4(cfg: dict[str, Any], audit_path: Path, pub: dict[str, Any]) -> dict[str, Any]:
    ep = cfg["endpoints"]["CP4"]
    min_n = int(ep["min_series_audited"])
    rows: list[dict[str, Any]] = []
    if audit_path.exists():
        import pandas as pd

        df = pd.read_csv(audit_path)
        rows = df.to_dict(orient="records")
    else:
        rows = pub.get("primary_endpoint_audit", {}).get("dataset_audit", [])

    n_audited = len(rows)
    any_linkable = any(bool(r.get("behavior_linkable")) for r in rows)
    passed = n_audited >= min_n
    return {
        "endpoint": "CP4",
        "executed": True,
        "passed": passed,
        "n_series_audited": n_audited,
        "min_required": min_n,
        "any_behavior_linkable": any_linkable,
        "linkable_series": [r.get("gse_id") or r.get("id") for r in rows if r.get("behavior_linkable")],
        "audit_source": str(audit_path) if audit_path.exists() else "PUBLIC_VALIDATION_ACCURATE_REPORT.json",
        "claim_limit": ep["claim_limit"],
    }


def run_all() -> dict[str, Any]:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    ri_val = _load_json(ROOT / "results" / "ri_validation" / "ri_validation_report.json")
    pub = _load_json(ROOT / "results" / "public_validation" / "PUBLIC_VALIDATION_ACCURATE_REPORT.json")
    bulk = _load_json(ROOT / "results" / "public_validation" / "GSE208605_bulk" / "GSE208605_BULK_ANALYSIS_REPORT.json")
    audit_path = ROOT / "results" / "public_validation" / "behavior_linkage_audit.csv"

    results = [
        _evaluate_cp1(cfg, ri_val),
        _evaluate_cp2(cfg, bulk),
        _evaluate_cp3(cfg, pub),
        _evaluate_cp4(cfg, audit_path, pub),
    ]
    n_pass = sum(1 for r in results if r.get("passed"))
    report: dict[str, Any] = {
        "addendum_id": cfg["addendum_id"],
        "parent_osf_doi": cfg["parent_osf_doi"],
        "parent_integrity_hash": cfg["parent_integrity_hash"],
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "facility_constraint": cfg["facility_constraint"],
        "deferred_endpoint": cfg["deferred_endpoint"],
        "endpoints": results,
        "summary": {
            "n_endpoints": len(results),
            "n_passed": n_pass,
            "all_passed": n_pass == len(results),
            "interpretation": (
                "Computational construct validity and feasibility tier; "
                "does NOT validate RI against functional recovery."
            ),
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    out_json = OUT / "COMPUTATIONAL_PRIMARY_REPORT.json"
    out_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    md_lines = [
        "# Computational Primary Report (CP1–CP4)",
        "",
        f"**Addendum:** {cfg['addendum_id']} | **OSF:** {cfg['parent_osf_doi']}",
        f"**Evaluated:** {report['evaluated_utc']}",
        "",
        f"**Deferred:** {cfg['deferred_endpoint']['description']}",
        "",
        "| Endpoint | Passed | Notes |",
        "|----------|--------|-------|",
    ]
    for r in results:
        note = r.get("claim_limit") or r.get("reason") or r.get("interpretation") or ""
        md_lines.append(f"| {r['endpoint']} | {r.get('passed')} | {note[:80]} |")
    md_lines.extend(["", report["summary"]["interpretation"]])
    (OUT / "COMPUTATIONAL_PRIMARY_REPORT.md").write_text("\n".join(md_lines), encoding="utf-8")
    return report
