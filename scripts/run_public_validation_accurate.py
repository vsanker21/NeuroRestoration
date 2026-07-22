#!/usr/bin/env python3
"""
Public computational validation (no fabricated behavior).

Place GEO matrices under data/ (or the configured cache), then:

  python scripts/run_public_validation_accurate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    atlas = ROOT / "results" / "mouse_atlas" / "mouse_integrated_atlas.h5ad"
    if not atlas.exists():
        print(f"Atlas not found at {atlas}; run: python run_mouse_atlas.py")
        sys.exit(1)

    from neurorestoration.public_validation_analysis import run_all

    report = run_all(atlas)
    print(json.dumps(report, indent=2, default=str))
    print(
        f"\nWrote {ROOT / 'results' / 'public_validation' / 'PUBLIC_VALIDATION_ACCURATE_REPORT.json'}"
    )


if __name__ == "__main__":
    main()
