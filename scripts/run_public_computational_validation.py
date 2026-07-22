#!/usr/bin/env python3
"""Redirect to scientifically accurate public validation (no fabricated behavior)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    subprocess.run([sys.executable, str(ROOT / "scripts" / "run_public_validation_accurate.py")], cwd=ROOT, check=False)
