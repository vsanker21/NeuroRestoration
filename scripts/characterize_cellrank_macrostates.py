#!/usr/bin/env python3
"""Differential markers per CellRank macrostate (dominant fate probability per cell)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results" / "advanced" / "cellrank_palantir"
LABELS_PATH = ROOT / "config" / "cellrank_macrostate_labels.json"

# Vascular repair / endothelial reference panel (mouse symbols)
VASCULAR_REPAIR_GENES = [
    "Kdr", "Flt1", "Tek", "Angpt1", "Angpt2", "Cldn5", "Pecam1", "Emcn", "Klf2", "Slco1a4",
]
OLIGO_REPAIR_GENES = ["Pdgfra", "Sox10", "Olig1", "Mbp", "Mog", "Plp1", "Opalin"]


def _fate_columns(obs: pd.DataFrame) -> list[str]:
    return sorted(
        [c for c in obs.columns if re.fullmatch(r"fate_\d+", str(c))],
        key=lambda x: int(str(x).split("_")[1]),
    )


def assign_dominant_macrostate(ad) -> str:
    """
    Assign each cell to the macrostate with highest fate probability.

    The `macrostates` obs column from CellRank often labels only terminal-state cells;
    fate_* probabilities cover the full subsample and are used for DE.
    """
    fate_cols = _fate_columns(ad.obs)
    if not fate_cols:
        raise ValueError("No fate_* probability columns in CellRank h5ad")
    probs = ad.obs[fate_cols].astype(float)
    if probs.isna().all(axis=None):
        raise ValueError("fate_* columns are all NaN")
    dominant = probs.idxmax(axis=1)
    # fate_4 -> 4 for compact group labels
    ad.obs["_macrostate"] = dominant.str.replace("fate_", "", regex=False).astype(str)
    n_labeled = int((~ad.obs["_macrostate"].isna()).sum())
    if n_labeled < 50:
        raise ValueError(f"Too few cells with fate assignments ({n_labeled})")
    return "_macrostate"


def _markers(h5: Path, cell_type: str, top_n: int = 25) -> pd.DataFrame:
    ad = sc.read_h5ad(h5)
    state_col = assign_dominant_macrostate(ad)
    # Drop states with very few cells (unstable Wilcoxon)
    counts = ad.obs[state_col].value_counts()
    keep_states = counts[counts >= 30].index.astype(str).tolist()
    ad = ad[ad.obs[state_col].isin(keep_states)].copy()
    if ad.n_obs < 100 or len(keep_states) < 2:
        return pd.DataFrame()

    sc.tl.rank_genes_groups(ad, groupby=state_col, method="wilcoxon", use_raw=False, pts=True)
    rows = []
    names = ad.uns["rank_genes_groups"]["names"]
    for st in keep_states:
        if st not in names.dtype.names:
            continue
        for i, g in enumerate(names[st][:top_n]):
            rows.append(
                {
                    "cell_type": cell_type,
                    "macrostate": st,
                    "rank": i + 1,
                    "gene": str(g),
                    "n_cells_state": int(counts[st]),
                }
            )
    return pd.DataFrame(rows)


def _signature_enrichment(ad, cell_type: str) -> dict:
    """Mean expression of repair panels by dominant macrostate."""
    state_col = assign_dominant_macrostate(ad)
    repair = VASCULAR_REPAIR_GENES if cell_type == "endothelial" else OLIGO_REPAIR_GENES
    genes = [g for g in repair if g in ad.var_names]
    if len(genes) < 3:
        return {"cell_type": cell_type, "error": "too few repair genes in object"}
    X = ad[:, genes].X
    if hasattr(X, "toarray"):
        X = X.toarray()
    expr = pd.DataFrame(X, index=ad.obs_names, columns=genes)
    expr[state_col] = ad.obs[state_col].values
    means = expr.groupby(state_col, observed=True).mean()
    return {
        "cell_type": cell_type,
        "repair_genes_used": genes,
        "mean_repair_score_by_state": {
            str(st): float(means.loc[st].mean()) for st in means.index
        },
    }


def _load_labels() -> dict:
    if LABELS_PATH.exists():
        return json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    return {}


if __name__ == "__main__":
    labels_cfg = _load_labels()
    frames = []
    enrichments = []
    for ct in ("endothelial", "opc"):
        p = OUT / f"{ct}_cellrank.h5ad"
        if not p.exists():
            continue
        ad = sc.read_h5ad(p)
        df = _markers(p, ct)
        if not df.empty:
            frames.append(df)
        enrichments.append(_signature_enrichment(ad, ct))

    out_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out_df.to_csv(OUT / "cellrank_macrostate_markers.csv", index=False)

    summary: dict = {
        "marker_genes_top10": {},
        "neutral_labels": {
            "endothelial": labels_cfg.get("endothelial", {}),
            "opc": labels_cfg.get("opc", {}),
        },
        "signature_enrichment": enrichments,
        "labeling_policy": (
            "Macrostates are named from DE markers and repair-gene panels only. "
            "Do not use restorative/repair fate language without functional assays."
        ),
    }
    if not out_df.empty:
        for (ct, st), g in out_df.groupby(["cell_type", "macrostate"]):
            label_map = labels_cfg.get(ct, {})
            neutral = label_map.get(str(st), f"macrostate_{st}")
            summary["marker_genes_top10"][f"{ct}_{st}_{neutral}"] = g["gene"].head(10).tolist()
        # State uniqueness check
        for ct in out_df["cell_type"].unique():
            tops = {
                st: tuple(out_df[(out_df["cell_type"] == ct) & (out_df["macrostate"] == st)].head(5)["gene"])
                for st in out_df[out_df["cell_type"] == ct]["macrostate"].unique()
            }
            unique_sets = len(set(tops.values()))
            summary[f"{ct}_distinct_top5_marker_sets"] = unique_sets

    (OUT / "cellrank_macrostate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(out_df.head(25))
    print(json.dumps(summary, indent=2)[:2500])
    print(f"Wrote {OUT / 'cellrank_macrostate_markers.csv'}")
