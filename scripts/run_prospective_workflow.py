#!/usr/bin/env python3
"""
Prospective validation workflow (post-OSF).

  python scripts/run_prospective_workflow.py              # readiness only
  python scripts/run_prospective_workflow.py --process-scrna
  python scripts/run_prospective_workflow.py --primary    # primary if ready
  python scripts/run_prospective_workflow.py --all
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def _run(cmd: list[str]) -> None:
    print(">>>", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--process-scrna", action="store_true")
    ap.add_argument("--primary", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    _run([PY, str(ROOT / "scripts" / "confirm_osf_registration.py")])
    _run([PY, str(ROOT / "scripts" / "check_prospective_cohort_readiness.py")])

    if args.process_scrna or args.all:
        _run([PY, str(ROOT / "scripts" / "process_prospective_scrna.py")])

    if args.primary or args.all:
        ready = json.loads(
            (ROOT / "results" / "prospective_primary_validation" / "cohort_readiness_report.json").read_text(
                encoding="utf-8"
            )
        )
        if ready.get("primary_analysis_ready"):
            _run([PY, str(ROOT / "scripts" / "run_prospective_primary_analysis.py")])
        else:
            print("Primary analysis skipped — cohort not ready (see readiness report).")


if __name__ == "__main__":
    main()
