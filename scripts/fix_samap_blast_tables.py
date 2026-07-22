#!/usr/bin/env python3
"""Reformat existing BLAST .raw files into SAMap map TSVs."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurorestoration.advanced.samap_blast import _run_blastp_pairs

if __name__ == "__main__":
    blast_bin = Path.home() / "miniconda3" / "envs" / "neurorestoration_samap_blast" / "bin"
    if blast_bin.exists():
        os.environ["PATH"] = str(blast_bin) + os.pathsep + os.environ.get("PATH", "")
    prot = ROOT / "results" / "advanced" / "samap_full" / "proteomes"
    maps = ROOT / "results" / "advanced" / "samap_full" / "maps" / "mouserat"
    n1 = _run_blastp_pairs(prot / "mouse_query.fasta", prot / "rat_subject.fasta", maps / "mouse_to_rat.txt")
    n2 = _run_blastp_pairs(prot / "rat_query.fasta", prot / "mouse_subject.fasta", maps / "rat_to_mouse.txt")
    print({"mouse_to_rat": n1, "rat_to_mouse": n2})
