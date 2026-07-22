"""GWAS gene-set enrichment for cell-type and NPI module programs."""
from __future__ import annotations

import json
from pathlib import Path

import gseapy as gp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..npi import load_gene_modules

ROOT = Path(__file__).resolve().parents[2]


def _gene_sets() -> dict[str, list[str]]:
    cfg = json.loads((ROOT / "config" / "stroke_gwas_genes.json").read_text(encoding="utf-8"))
    mods = load_gene_modules()
    sets = {
        "GWAS_stroke_risk": [g for g in cfg["risk_genes"] if isinstance(g, str) and len(g) < 20],
        "GWAS_vascular_remodeling": cfg.get("protective_or_vascular_remodeling", []),
    }
    for name, genes in mods["modules"].items():
        sets[f"NPI_{name}"] = genes
    for ct, genes in mods["cell_type_markers"].items():
        sets[f"CT_{ct}"] = genes
    return sets


def run_enrichr_overlap(out_dir: Path) -> pd.DataFrame:
    """Fisher-like overlap of query sets vs GWAS stroke genes via Enrichr + hypergeometric."""
    sets = _gene_sets()
    gwas = set(g.upper() for g in sets["GWAS_stroke_risk"])
    rows = []
    universe = set()
    for k, genes in sets.items():
        universe.update(g.upper() for g in genes)
    n_universe = len(universe) or 20000

    for name, genes in sets.items():
        if name.startswith("GWAS"):
            continue
        q = set(g.upper() for g in genes)
        overlap = q & gwas
        k = len(overlap)
        n = len(q)
        M = n_universe
        N = len(gwas)
        # hypergeometric survival
        from scipy.stats import hypergeom

        p = hypergeom.sf(k - 1, M, N, n) if n > 0 else 1.0
        rows.append(
            {
                "query_set": name,
                "n_query": n,
                "n_overlap": k,
                "overlap_genes": ";".join(sorted(overlap)[:30]),
                "pvalue": float(p),
            }
        )
    df = pd.DataFrame(rows).sort_values("pvalue")
    df.to_csv(out_dir / "gwas_overlap_hypergeom.csv", index=False)
    return df


def run_enrichr_library(query_name: str, genes: list[str], out_dir: Path) -> pd.DataFrame | None:
    try:
        enr = gp.enrichr(
            gene_list=genes[:500],
            gene_sets=["GO_Biological_Process_2023", "OMIM_Expanded", "GWAS_Catalog_2023"],
            organism="Mouse",
            outdir=str(out_dir / "enrichr"),
            cutoff=0.5,
        )
        if enr is not None and enr.results is not None:
            res = enr.results
            res.to_csv(out_dir / f"enrichr_{query_name}.csv", index=False)
            return res
    except Exception:
        return None
    return None


def run_gwas_enrichment(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    sets = _gene_sets()
    overlap = run_enrichr_overlap(out_dir)

    enrichr_hits = {}
    for key in ["NPI_angiogenesis", "NPI_remyelination", "CT_endothelial", "CT_opc", "CT_microglia"]:
        if key in sets:
            r = run_enrichr_library(key, sets[key], out_dir)
            if r is not None:
                enrichr_hits[key] = int(len(r))

    fig, ax = plt.subplots(figsize=(8, max(4, len(overlap) * 0.2)))
    sub = overlap.head(15)
    ax.barh(sub["query_set"], -np.log10(sub["pvalue"].clip(1e-20)))
    ax.set_xlabel("-log10(p) overlap with GWAS stroke risk genes")
    ax.set_title("Cell-type / NPI programs vs stroke GWAS loci")
    fig.tight_layout()
    fig.savefig(out_dir / "gwas_enrichment_bar.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "n_sets_tested": int(len(overlap)),
        "significant_005": int((overlap["pvalue"] < 0.05).sum()),
        "enrichr_ran": enrichr_hits,
    }
    import subprocess
    import sys

    ext_lists = (out_dir.parent / "gwas_external" / "gene_lists").resolve()
    try:
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "prepare_ldsc_gene_lists.py"),
                "--out",
                str(ext_lists),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        summary["ldsc_magma_gene_lists"] = {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "out_dir": str(ext_lists),
            "stderr_tail": (proc.stderr or "")[-500:] if proc.stderr else "",
        }
    except Exception as e:
        summary["ldsc_magma_gene_lists"] = {"ok": False, "error": str(e)}

    (out_dir / "gwas_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
