#!/usr/bin/env python3
"""Re-export celloracle_top_edges.csv from existing .celloracle.links."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurorestoration.advanced.celloracle_grn import export_top_edges_from_links_file

if __name__ == "__main__":
    out = ROOT / "results" / "advanced" / "celloracle_grn"
    links_path = out / "celloracle_grn.celloracle.links"
    edge_df = export_top_edges_from_links_file(links_path, out)
    report_path = out / "celloracle_grn_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    report["n_top_edges_exported"] = int(len(edge_df))
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print({"n_top_edges_exported": len(edge_df), "csv": str(out / "celloracle_top_edges.csv")})
