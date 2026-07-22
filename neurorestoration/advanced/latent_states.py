"""MOFA+ and scVI latent 'restoration states' across cohorts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import muon as mu
import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData


def _sanitize_obs_for_h5ad(obs: pd.DataFrame) -> pd.DataFrame:
    """AnnData/h5py cannot write pandas nullable integer columns with NA."""
    out = obs.copy()
    for col in out.columns:
        s = out[col]
        if pd.api.types.is_categorical_dtype(s):
            continue
        if pd.api.types.is_extension_array_dtype(s.dtype) and pd.api.types.is_numeric_dtype(s):
            out[col] = s.astype(np.float64)
        elif s.isna().any() and pd.api.types.is_integer_dtype(s):
            out[col] = s.astype(np.float64)
    return out


def _pseudobulk_by_sample(adata: AnnData, max_genes: int = 1500) -> AnnData:
    """Sample-level pseudobulk (reduces MOFA+ / scVI to biologically independent units)."""
    if "counts" in adata.layers:
        adata.X = adata.layers["counts"].copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=max_genes, flavor="seurat")
    adata = adata[:, adata.var["highly_variable"]].copy()
    samples = adata.obs["sample_id"].astype(str).unique()
    mats, obs_rows = [], []
    for sid in samples:
        x = adata[adata.obs["sample_id"] == sid].X
        if hasattr(x, "toarray"):
            x = x.toarray()
        mats.append(np.asarray(x).mean(axis=0))
        mask = adata.obs["sample_id"] == sid
        row = adata.obs[mask].iloc[0].to_dict()
        row["sample_id"] = sid
        row["n_cells"] = int(mask.sum())
        for col in adata.obs.columns:
            if col.startswith("npi_") or col == "NPI":
                row[col] = float(adata.obs.loc[mask, col].mean())
        obs_rows.append(row)
    pb = AnnData(X=np.vstack(mats), obs=pd.DataFrame(obs_rows), var=adata.var.copy())
    return pb


def run_mofa(
    adata: AnnData,
    out_dir: Path,
    n_factors: int = 5,
    max_cells_for_pb: int = 80000,
) -> AnnData:
    """MOFA+ on multi-view sample pseudobulk (one view per GEO dataset)."""
    sub = adata
    if sub.n_obs > max_cells_for_pb:
        sc.pp.subsample(sub, n_obs=max_cells_for_pb, random_state=42)
    pb = _pseudobulk_by_sample(sub)
    all_na = [c for c in pb.obs.columns if pb.obs[c].isna().all()]
    if all_na:
        pb.obs = pb.obs.drop(columns=all_na)
    pb.obs = _sanitize_obs_for_h5ad(pb.obs)
    # Multi-view MOFA: expression + NPI module scores per sample (restoration state axes)
    mod_scores = [
        c
        for c in pb.obs.columns
        if (c.startswith("npi_") or c == "NPI") and pb.obs[c].notna().any()
    ]
    # attach mean NPI from cell-level if not on pseudobulk
    if "NPI" not in mod_scores and "NPI" in adata.obs.columns:
        npi_by_sample = adata.obs.groupby("sample_id", observed=True)["NPI"].mean()
        pb.obs["NPI"] = pb.obs["sample_id"].map(npi_by_sample)
        mod_scores = [c for c in pb.obs.columns if c.startswith("npi_") or c == "NPI"]
    if mod_scores:
        score_mat = pb.obs[mod_scores].astype(float).values
        score_adata = AnnData(
            X=score_mat,
            obs=_sanitize_obs_for_h5ad(pb.obs),
            var=pd.DataFrame(index=mod_scores),
        )
        mdata = mu.MuData({"expression": pb, "npi_modules": score_adata})
        mdata.obs_names = pb.obs_names
    else:
        mdata = mu.MuData({"expression": pb})
    mdata.obs = _sanitize_obs_for_h5ad(mdata.obs)
    for _name, mod in mdata.mod.items():
        mod.obs = _sanitize_obs_for_h5ad(mod.obs)
    mu.tl.mofa(mdata, n_factors=n_factors, use_raw=False, outfile=None)
    factors = mdata.obsm["X_mofa"]
    factor_df = pd.DataFrame(
        factors,
        index=mdata.obs_names,
        columns=[f"MOFA_{i+1}" for i in range(factors.shape[1])],
    )
    pb.obs = _sanitize_obs_for_h5ad(pb.obs.join(factor_df))
    pb.write_h5ad(out_dir / "mofa_sample_factors.h5ad")
    factor_df.to_csv(out_dir / "mofa_factors.csv")
    _plot_mofa(pb, out_dir)
    return pb


def _plot_mofa(pb: AnnData, out_dir: Path) -> None:
    import seaborn as sns

    fac = [c for c in pb.obs.columns if c.startswith("MOFA_")]
    if not fac:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(
        data=pb.obs,
        x=fac[0],
        y=fac[1] if len(fac) > 1 else fac[0],
        hue="dataset",
        style="condition" if "condition" in pb.obs else None,
        s=120,
        ax=ax,
    )
    ax.set_title("MOFA+ restoration factors (sample pseudobulk)")
    fig.tight_layout()
    fig.savefig(out_dir / "mofa_factors_scatter.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_scvi(
    adata: AnnData,
    out_dir: Path,
    max_cells: int = 40000,
    n_latent: int = 15,
    max_epochs: int = 100,
    use_gpu: bool = True,
) -> AnnData:
    """scVI latent embedding as complementary restoration-state space."""
    import scvi

    from ..gpu import scvi_train_kwargs

    train_kw = scvi_train_kwargs(prefer_gpu=use_gpu)
    sub = adata
    if sub.n_obs > max_cells:
        sc.pp.subsample(sub, n_obs=max_cells, random_state=42)
    if "counts" not in sub.layers:
        sub.layers["counts"] = sub.X.copy()
    scvi.model.SCVI.setup_anndata(sub, layer="counts", batch_key="dataset")
    model = scvi.model.SCVI(sub, n_latent=n_latent, gene_likelihood="nb")
    model.train(
        max_epochs=max_epochs,
        accelerator=train_kw["accelerator"],
        devices=train_kw["devices"],
    )
    sub.uns["scvi_train_device"] = train_kw["device_name"]
    sub.obsm["X_scVI"] = model.get_latent_representation()
    sc.pp.neighbors(sub, use_rep="X_scVI", n_neighbors=15)
    sc.tl.umap(sub, min_dist=0.3)
    sub.obs[[f"scVI_{i+1}" for i in range(n_latent)]] = sub.obsm["X_scVI"][:, :n_latent]
    model.save(out_dir / "scvi_model", overwrite=True)
    sub.obs = _sanitize_obs_for_h5ad(sub.obs)
    sub.write_h5ad(out_dir / "scvi_latent.h5ad")
    sc.pl.umap(sub, color=["dataset", "age_group", "NPI", "cell_type_major"], wspace=0.35, show=False)
    plt.savefig(out_dir / "scvi_umap.png", dpi=150, bbox_inches="tight")
    plt.close()
    return sub
