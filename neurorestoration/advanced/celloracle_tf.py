"""In silico TF perturbation (CellOracle-style via decoupler DoRothEA + module rescore)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData

from ..npi import load_gene_modules, score_modules


def _probe_celloracle_import(out_dir: Path) -> dict:
    """
    Native CellOracle needs velocyto/pysam and a GRN; often conda/Linux only.

    Report DoRothEA-based in silico TF perturbation as the implemented
    substitute when CellOracle import fails (equivalent scientific intent: TF→target→program).
    """
    import json

    out_dir.mkdir(parents=True, exist_ok=True)
    status: dict = {"celloracle_import_ok": False, "error": None}
    try:
        import celloracle as co  # noqa: F401

        status["celloracle_import_ok"] = True
        status["version"] = getattr(co, "__version__", "unknown")
    except Exception as e:
        status["error"] = str(e)
        status["note"] = (
            "Use conda env (environment/conda_full_linux_osx.yml) on Linux/WSL for "
            "velocyto + celloracle; Windows pip commonly blocks this stack."
        )
    (out_dir / "celloracle_import_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    return status


def run_tf_perturbation(
    adata: AnnData,
    out_dir: Path,
    cell_types: list[str] | None = None,
    top_tfs: int = 15,
    max_cells: int = 6000,
) -> pd.DataFrame:
    """
    Estimate TF activity (DoRothEA A/B/C) and simulate knockdown effect on NPI modules.

    CellOracle-equivalent logic: perturb TF targets → rescore angiogenesis/remyelination modules.
    """
    import decoupler as dc

    _probe_celloracle_import(out_dir)

    cell_types = cell_types or ["endothelial", "opc", "astrocyte", "microglia"]
    sub = adata[adata.obs["cell_type_major"].isin(cell_types)].copy()
    if sub.n_obs > max_cells:
        sc.pp.subsample(sub, n_obs=max_cells, random_state=42)
    if sub.raw is not None:
        sub = sub.raw.to_adata()
        sub.obs = adata.obs.loc[sub.obs_names].copy()
    sc.pp.normalize_total(sub, target_sum=1e4)
    sc.pp.log1p(sub)

    net = dc.op.dorothea(organism="mouse", levels=["A", "B", "C"])
    dc.mt.ulm(sub, net, tmin=3)
    # decoupler stores in obsm['score_ulm'] or similar
    if "score_ulm" not in sub.obsm:
        raise RuntimeError("DoRothEA ULM failed — missing score_ulm in obsm")
    tf_mat = sub.obsm["score_ulm"]
    if hasattr(tf_mat, "toarray"):
        tf_mat = tf_mat.toarray()
    # Map columns to TF names via decoupler network order (sources)
    tfs_ordered = list(net["source"].unique())
    if tf_mat.shape[1] <= len(tfs_ordered):
        tf_activity = pd.Series(tf_mat.mean(axis=0), index=tfs_ordered[: tf_mat.shape[1]])
    else:
        tf_activity = pd.Series(tf_mat.mean(axis=0))

    modules = load_gene_modules()["modules"]
    focus_modules = ["angiogenesis", "remyelination"]
    baseline = score_modules(sub.copy(), {k: modules[k] for k in focus_modules})

    rows = []
    # top TFs by mean activity
    if hasattr(tf_activity, "sort_values"):
        top = tf_activity.sort_values(ascending=False).head(top_tfs).index.tolist()
    else:
        top = list(range(min(top_tfs, tf_mat.shape[1])))

    net_sources = set(net["source"].astype(str))
    for tf in top:
        tf = str(tf)
        targets = net.loc[net["source"] == tf, "target"].unique().tolist() if tf in net_sources else []
        targets = [t for t in targets if t in sub.var_names]
        if len(targets) < 3:
            continue
        pert = sub.copy()
        X = pert.X.toarray() if hasattr(pert.X, "toarray") else np.asarray(pert.X)
        for g in targets:
            j = pert.var_names.get_loc(g)
            X[:, j] *= 0.25  # knockdown
        pert.X = X
        pert = score_modules(pert, {k: modules[k] for k in focus_modules})
        for mod in focus_modules:
            col = f"npi_{mod}"
            if col in baseline.obs and col in pert.obs:
                delta = float(pert.obs[col].mean() - baseline.obs[col].mean())
                rows.append({"TF": tf, "module": mod, "delta_module_score": delta, "n_targets": len(targets)})

    df = pd.DataFrame(rows)
    if df.empty:
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / "tf_perturbation_effects.csv", index=False)
        return df
    df = df.sort_values("delta_module_score", ascending=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "tf_perturbation_effects.csv", index=False)
    if not df.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        topd = df.head(20)
        ax.barh(
            topd["TF"] + " → " + topd["module"],
            topd["delta_module_score"],
        )
        ax.set_xlabel("Δ module score after TF knockdown (in silico)")
        ax.set_title("CellOracle-style TF perturbation (DoRothEA + module rescore)")
        fig.tight_layout()
        fig.savefig(out_dir / "tf_perturbation_bar.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    return df
