#!/usr/bin/env python3
"""
Export one-gene-per-line lists for LDSC-SEG / MAGMA from in-repo NPI + cell-type modules.

Does not run LDSC or MAGMA (external binaries + harmonized GWAS summary statistics).

Harmonized public stroke GWAS (examples — verify current release):
  - MEGASTROKE / GIGASTROKE meta-analysis (check GWAS Catalog GCST + companion sumstats).
  - IEU OpenGWAS (MR-Base) harmonized .gz sumstats when accession is public.

Environment variables (optional) for your local pipeline wrapper:
  LDSC_MUNGED_SUMSTATS  path to .sumstats.gz after munge_sumstats.py
  MAGMA_GENE_LOC        path to NCBI37/NCBI38 gene location file from MAGMA distribution
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Write gene lists for LDSC-SEG / MAGMA.")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "advanced" / "gwas_external" / "gene_lists",
        help="Output directory for .txt gene lists",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from neurorestoration.npi import load_gene_modules

    mods = load_gene_modules()
    manifest: dict[str, object] = {"lists": []}

    def write_list(name: str, genes: list[str]) -> None:
        clean = sorted({g.upper() for g in genes if isinstance(g, str) and g.strip()})
        p = args.out / f"{name}.txt"
        p.write_text("\n".join(clean) + "\n", encoding="utf-8")
        manifest["lists"].append({"name": name, "n_genes": len(clean), "path": str(p)})

    for mod_name, genes in mods["modules"].items():
        write_list(f"NPI_{mod_name}", genes)
    for ct, genes in mods["cell_type_markers"].items():
        write_list(f"CT_{ct}", genes)

    cfg = json.loads((ROOT / "config" / "stroke_gwas_genes.json").read_text(encoding="utf-8"))
    write_list("GWAS_stroke_risk_curated", cfg.get("risk_genes", []))

    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Wrote", len(manifest["lists"]), "gene lists to", args.out)


if __name__ == "__main__":
    main()
