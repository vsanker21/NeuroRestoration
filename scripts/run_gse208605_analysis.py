#!/usr/bin/env python3
"""Load GSE208605 bulk counts from local cache and score locked RI modules."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurorestoration.gse208605_bulk import ingest_from_local, run_analysis


def main() -> int:
    ingest_from_local()
    rep = run_analysis()
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
