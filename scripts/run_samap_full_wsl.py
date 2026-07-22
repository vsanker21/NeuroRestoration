#!/usr/bin/env python3
"""Run full SAMap BLAST + mapping (WSL neurorestoration_full)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurorestoration.advanced.samap_blast import run_samap_full

if __name__ == "__main__":
    blast_bin = Path.home() / "miniconda3" / "envs" / "neurorestoration_samap_blast" / "bin"
    if blast_bin.exists():
        os.environ["PATH"] = str(blast_bin) + os.pathsep + os.environ.get("PATH", "")
    out = ROOT / "results" / "advanced" / "samap_full"
    rep = run_samap_full(ROOT, out, use_real_blast=True)
    print(rep)
