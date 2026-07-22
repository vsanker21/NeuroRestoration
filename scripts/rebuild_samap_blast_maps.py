#!/usr/bin/env python3
"""Rebuild SAMap BLAST map TSVs only (no SAMAP.run)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurorestoration.advanced.samap_blast import build_blast_maps

if __name__ == "__main__":
    blast_bin = Path.home() / "miniconda3" / "envs" / "neurorestoration_samap_blast" / "bin"
    if blast_bin.exists():
        os.environ["PATH"] = str(blast_bin) + os.pathsep + os.environ.get("PATH", "")
    out = ROOT / "results" / "advanced" / "samap_full"
    info = build_blast_maps(ROOT, out, use_real_blast=True)
    print(info)
