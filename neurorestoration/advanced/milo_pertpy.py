"""Official Milo via pertpy (requires `compat_pertpy.apply_scanpy_pertpy_compat()` before import)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import scanpy as sc
from anndata import AnnData

from ..compat_pertpy import apply_scanpy_pertpy_compat


def run_milo_pertpy(
    adata: AnnData,
    out_dir: Path,
    cohort_dataset: str = "GSE225948",
    sample_col: str = "sample_id",
    design: str = "~age_group",
    compare_levels: tuple[str, str] = ("young", "aged"),
    n_sample: int = 8000,
    prop: float = 0.08,
) -> pd.DataFrame:
    """
    Milo differential abundance on graph neighbourhoods (pertpy implementation).

    Design follows Dann et al. Nat Biotechnol 2022: test whether aged cells are
    enriched in sampled kNN neighbourhoods vs young, accounting for sample structure.
    """
    apply_scanpy_pertpy_compat()
    from pertpy.tools import Milo

    mask = (adata.obs["dataset"].astype(str) == cohort_dataset) & (
        adata.obs["age_group"].astype(str).isin(compare_levels)
    )
    sub = adata[mask].copy()
    if sub.n_obs > n_sample:
        sc.pp.subsample(sub, n_obs=n_sample, random_state=42)

    if sub.raw is not None:
        sub = sub.raw.to_adata()
        sub.obs = adata.obs.loc[sub.obs_names].copy()

    sub.obs[sample_col] = sub.obs[sample_col].astype(str)
    sub.obs["age_group"] = pd.Categorical(
        sub.obs["age_group"].astype(str),
        categories=list(compare_levels),
    )

    sc.pp.normalize_total(sub, target_sum=1e4)
    sc.pp.log1p(sub)
    sc.pp.highly_variable_genes(sub, n_top_genes=2000, flavor="seurat")
    sub = sub[:, sub.var["highly_variable"]].copy()
    sc.pp.scale(sub, max_value=10)
    sc.tl.pca(sub, n_comps=30)
    sc.pp.neighbors(sub, n_neighbors=30, n_pcs=25)

    milo = Milo()
    mdata = milo.load(sub, feature_key="rna")
    milo.make_nhoods(mdata["rna"], prop=prop, seed=42)
    mdata = milo.count_nhoods(mdata, sample_col=sample_col)
    milo.da_nhoods(mdata, design=design, solver="pydeseq2")

    da = mdata["milo"].var.copy()
    out_dir.mkdir(parents=True, exist_ok=True)
    da.to_csv(out_dir / "milo_pertpy_da_nhoods.csv")
    mdata.write(out_dir / "milo_pertpy_mdata.h5mu")

    try:
        milo.plot_da_beeswarm(mdata, alpha=0.1, figsize=(10, 6))
        plt.savefig(out_dir / "milo_pertpy_da_beeswarm.png", dpi=150, bbox_inches="tight")
        plt.close()
    except Exception:
        pass

    return da.reset_index()
