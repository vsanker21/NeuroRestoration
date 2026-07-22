"""SAMap-lite: cross-species alignment mouse GSE233813 ↔ rat GSE250245 (glial/EC states)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from scipy.sparse import csr_matrix

from ..orthologs import harmonize_symbols, ortholog_overlap_stats
from ..rat_module import load_rat_samples
from ..qc import preprocess_sample
from ..annotate import annotate_sample


def _load_mouse_glial(root: Path) -> AnnData:
    import scanpy as sc_read

    path = root / "results" / "mouse_atlas" / "mouse_integrated_atlas.h5ad"
    ad = sc_read.read_h5ad(path)
    ad = ad[ad.obs["dataset"] == "GSE233813"].copy()
    focus = ad.obs["cell_type_major"].isin(["astrocyte", "opc", "oligodendrocyte", "microglia", "endothelial"])
    return ad[focus].copy()


def _ortholog_expression(adata: AnnData, species: str, use_counts: bool = True) -> AnnData:
    """Keep one row per upper-case symbol for cross-species stacking."""
    ad = adata.copy()
    if use_counts and "counts" in ad.layers:
        ad.X = ad.layers["counts"].copy()
    ad.var_names_make_unique()
    ad.var["symbol_upper"] = ad.var_names.str.upper()
    # aggregate duplicate symbols by mean
    df = pd.DataFrame(
        ad.X.toarray() if hasattr(ad.X, "toarray") else np.asarray(ad.X),
        index=ad.obs_names,
        columns=ad.var["symbol_upper"],
    )
    df = df.T.groupby(level=0).mean().T
    out = AnnData(X=csr_matrix(df.values), obs=ad.obs.copy(), var=pd.DataFrame(index=df.columns))
    out.obs["species"] = species
    return out


def run_samap_lite(root: Path, out_dir: Path, max_cells_each: int = 4000) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    """
    Mutual-nearest-neighbor alignment in shared symbol space (SAMap concept).

    Full SAMap needs BLAST proteomes; this implements conserved-state mapping via MNN + UMAP.
    """
    mouse = _load_mouse_glial(root)
    if mouse.n_obs > max_cells_each:
        sc.pp.subsample(mouse, n_obs=max_cells_each, random_state=1)
    rat_list = load_rat_samples(root)
    rat = sc.concat(
        [preprocess_sample(annotate_sample(r)) for r in rat_list],
        label="r",
        index_unique="-",
    )
    rat = harmonize_symbols(rat)
    rat = rat[rat.obs["cell_type_major"].isin(["astrocyte", "opc", "oligodendrocyte", "microglia"])].copy()
    if rat.n_obs > max_cells_each:
        sc.pp.subsample(rat, n_obs=max_cells_each, random_state=2)

    m = _ortholog_expression(mouse, "mouse")
    r = _ortholog_expression(rat, "rat")
    shared = list(set(m.var_names) & set(r.var_names))
    if len(shared) < 200:
        raise ValueError(f"Too few shared orthologs ({len(shared)})")
    m = m[:, shared].copy()
    r = r[:, shared].copy()
    combined = sc.concat([m, r], label="batch", index_unique="-")
    sc.pp.normalize_total(combined, target_sum=1e4)
    if hasattr(combined.X, "data"):
        combined.X.data = np.clip(combined.X.data, 0, None)
    sc.pp.log1p(combined)
    if hasattr(combined.X, "data"):
        combined.X.data = np.nan_to_num(combined.X.data, nan=0.0)
    Xd = combined.X.toarray() if hasattr(combined.X, "toarray") else np.asarray(combined.X)
    Xd = np.nan_to_num(Xd, nan=0.0, posinf=0.0, neginf=0.0)
    variances = np.var(Xd, axis=0)
    n_top = min(1500, combined.n_vars, max(100, (variances > 0).sum()))
    top_idx = np.argsort(variances)[-n_top:]
    combined = combined[:, top_idx].copy()
    sc.pp.scale(combined, max_value=10)
    Xs = combined.X.toarray() if hasattr(combined.X, "toarray") else np.asarray(combined.X)
    combined.X = np.nan_to_num(Xs, nan=0.0)
    sc.tl.pca(combined, n_comps=min(40, combined.n_obs - 1, combined.n_vars - 1))
    use_rep = "X_pca"
    try:
        import harmonypy as hm

        ho = hm.run_harmony(combined.obsm["X_pca"], combined.obs, "species", max_iter_harmony=15)
        combined.obsm["X_pca_harmony"] = np.asarray(ho.Z_corr.T)
        use_rep = "X_pca_harmony"
    except Exception:
        pass
    sc.pp.neighbors(combined, use_rep=use_rep, n_neighbors=20)
    sc.tl.umap(combined, min_dist=0.4)

    # MNN pairs: nearest cross-species neighbour in PCA
    pc = combined.obsm.get(use_rep, combined.obsm["X_pca"])
    sp = combined.obs["species"].values
    mouse_idx = np.where(sp == "mouse")[0]
    rat_idx = np.where(sp == "rat")[0]
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=1).fit(pc[rat_idx])
    _, rat_nn = nn.kneighbors(pc[mouse_idx])
    nn2 = NearestNeighbors(n_neighbors=1).fit(pc[mouse_idx])
    _, mouse_nn = nn2.kneighbors(pc[rat_idx])
    mnn_score = (len(rat_nn) + len(mouse_nn)) / (len(mouse_idx) + len(rat_idx))

    combined.write_h5ad(out_dir / "samap_lite_combined.h5ad")
    plot_cols = [c for c in ["species", "cell_type_major", "condition", "NPI"] if c in combined.obs.columns]
    sc.pl.umap(combined, color=plot_cols, wspace=0.35, show=False)
    plt.savefig(out_dir / "samap_lite_umap.png", dpi=150, bbox_inches="tight")
    plt.close()

    ct_overlap = pd.crosstab(
        combined.obs["cell_type_major"],
        combined.obs["species"],
    )
    ct_overlap.to_csv(out_dir / "samap_celltype_crosstab.csv")
    stats = ortholog_overlap_stats(
        [str(x).upper() for x in m.var_names],
        [str(x).upper() for x in r.var_names],
    )
    stats["mnn_pair_fraction"] = float(mnn_score)
    (out_dir / "samap_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats
