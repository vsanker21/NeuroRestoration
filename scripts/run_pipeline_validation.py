#!/usr/bin/env python3
"""Run NPI / RI / computational validation analyses (no external packaging steps)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    py = sys.executable
    steps = [
        [py, str(ROOT / "scripts" / "run_npi_validation.py")],
        [py, str(ROOT / "scripts" / "run_npi_external_validation.py")],
        [py, str(ROOT / "scripts" / "run_geo_external_validation.py")],
        [py, str(ROOT / "scripts" / "characterize_cellrank_macrostates.py")],
        [py, str(ROOT / "scripts" / "run_recovery_index_preregistration.py")],
        [py, str(ROOT / "scripts" / "run_public_validation_accurate.py")],
        [py, str(ROOT / "scripts" / "run_computational_primary.py")],
        [py, str(ROOT / "scripts" / "run_ri_robustness.py")],
        [py, str(ROOT / "scripts" / "run_cellrank_fate_permutation.py")],
        [py, str(ROOT / "scripts" / "run_ldsc_magma_if_available.py")],
    ]
    failed = []
    for cmd in steps:
        print(">>>", " ".join(cmd))
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            failed.append(cmd[-1])
    if failed:
        print("Completed with issues:", ", ".join(Path(f).name for f in failed))
        return 1
    print("Validation analyses finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
