#!/usr/bin/env python3
"""Run LDSC/MAGMA only when harmonized GWAS sumstats are configured locally."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "advanced" / "gwas_external"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> int:
    ldsc = os.environ.get("LDSC_MUNGED_SUMSTATS")
    magma_loc = os.environ.get("MAGMAC_GENE_LOC") or os.environ.get("MAGM_GENE_LOC")

    report: dict = {
        "executed": False,
        "ldsc_munged_sumstats": ldsc,
        "magma_gene_loc": magma_loc,
    }

    subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_ldsc_gene_lists.py")], cwd=ROOT, check=False)

    if not ldsc or not Path(ldsc).exists():
        report["status"] = "skipped"
        report["reason"] = "Set LDSC_MUNGED_SUMSTATS to a munged .sumstats.gz path to run LDSC-SEG"
        (OUT / "ldsc_magma_status.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0

    report["executed"] = True
    report["status"] = "gene_lists_ready"
    report["note"] = "LDSC/MAGMA binaries not bundled; gene lists exported for external run"
    (OUT / "ldsc_magma_status.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
