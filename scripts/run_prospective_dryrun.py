#!/usr/bin/env python3
"""Prospective primary analysis dry-run + dropout power tables."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results" / "recovery_index_preregistration"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> int:
    from neurorestoration.recovery_index_power import build_dropout_power_table, build_power_table, monte_carlo_power
    from neurorestoration.recovery_index import load_recovery_index_config

    cfg = load_recovery_index_config()
    pa = cfg["primary_analysis"]

    power_df = build_power_table(
        effect_sizes=pa["power"]["effect_sizes_to_plan"] + [0.4, 0.8],
        alpha=pa["statistical_test"]["alpha"],
        target_power=pa["power"]["target_power"],
        n_grid=[8, 10, 12, 14, 16, 18, 20, 22, 24],
    )
    power_df.to_csv(OUT / "power_analysis_extended.csv", index=False)

    dropout_df = build_dropout_power_table(n_sim=2000)
    dropout_df.to_csv(OUT / "power_dropout_monte_carlo.csv", index=False)

    mc = [monte_carlo_power(n, 0.6, n_sim=5000) for n in [8, 10, 12, 14, 16, 20]]
    (OUT / "power_monte_carlo_extended.json").write_text(json.dumps(mc, indent=2), encoding="utf-8")

    print("Running prospective primary analysis --demo ...")
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_prospective_primary_analysis.py"), "--demo"],
        cwd=ROOT,
    )
    summary = {
        "dropout_power_csv": str(OUT / "power_dropout_monte_carlo.csv"),
        "power_extended_csv": str(OUT / "power_analysis_extended.csv"),
        "prospective_demo_exit_code": r.returncode,
        "prospective_report": str(ROOT / "results" / "prospective_primary_validation"),
    }
    (OUT / "prospective_dryrun_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
