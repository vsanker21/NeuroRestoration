"""Major cell-type annotation via canonical marker scores (pre-integration)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData

from .npi import _present_genes, load_gene_modules

_DATASET_CELL_TYPES: dict[str, list[str]] = {
    "GSE174574": [
        "neuron",
        "astrocyte",
        "opc",
        "oligodendrocyte",
        "microglia",
        "macrophage",
        "endothelial",
        "pericyte",
        "t_cell",
        "b_cell",
    ],
    "GSE233813": ["astrocyte", "opc", "oligodendrocyte", "microglia", "neuron"],
    "GSE225948": ["endothelial", "microglia", "macrophage", "t_cell", "b_cell"],
    "GSE250245": ["astrocyte", "opc", "oligodendrocyte", "microglia", "neuron"],
    "PROSPECTIVE_RI_VALIDATION": [
        "endothelial",
        "microglia",
        "macrophage",
        "opc",
        "oligodendrocyte",
        "astrocyte",
        "neuron",
        "pericyte",
    ],
}


def _score_markers(adata: AnnData, markers: dict[str, list[str]]) -> pd.DataFrame:
    scores: dict[str, np.ndarray] = {}
    for ct, genes in markers.items():
        use = _present_genes(adata, genes)
        key = f"score_{ct}"
        if len(use) >= 2:
            sc.tl.score_genes(adata, gene_list=use, score_name=key)
            scores[ct] = adata.obs[key].values
        else:
            scores[ct] = np.full(adata.n_obs, -np.inf)
    return pd.DataFrame(scores, index=adata.obs_names)


def annotate_sample(adata: AnnData) -> AnnData:
    """Annotate one sample before batch integration (avoids cross-cohort marker bias)."""
    ds = str(adata.obs["dataset"].iloc[0])
    cfg = load_gene_modules()
    markers = cfg["cell_type_markers"]
    allowed = _DATASET_CELL_TYPES.get(ds, list(markers.keys()))
    score_df = _score_markers(adata, markers)
    sub = score_df[[c for c in allowed if c in score_df.columns]]
    adata.obs["cell_type_major"] = sub.idxmax(axis=1)
    adata.obs["cell_type_confidence"] = sub.max(axis=1) - sub.apply(
        lambda r: r.nlargest(2).iloc[-1] if len(r) > 1 else 0, axis=1
    )
    return adata


def assign_major_cell_types(adata: AnnData) -> AnnData:
    """Re-annotate integrated atlas using per-dataset subsets (expression not batch-corrected)."""
    labels = []
    for ds in adata.obs["dataset"].astype(str).unique():
        sub = adata[adata.obs["dataset"] == ds].copy()
        annotate_sample(sub)
        labels.append(sub.obs["cell_type_major"])
    adata.obs["cell_type_major"] = pd.concat(labels).reindex(adata.obs_names)
    return adata
