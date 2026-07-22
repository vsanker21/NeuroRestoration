"""Comparative NPI analyses: age, time, condition (project aim 6)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from anndata import AnnData


def summarize_npi(adata: AnnData, group_cols: list[str]) -> pd.DataFrame:
    gcols = list(dict.fromkeys([c for c in group_cols if c in adata.obs.columns] + ["cell_type_major"]))
    cols = ["NPI"] + gcols
    df = adata.obs[cols].copy()
    agg = (
        df.groupby(gcols, observed=True)["NPI"]
        .agg(["mean", "median", "std", "count"])
        .reset_index()
    )
    return agg


def plot_npi_by_age_time(adata: AnnData, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    focus = adata.obs["cell_type_major"].isin(
        ["endothelial", "opc", "microglia", "macrophage", "astrocyte", "oligodendrocyte"]
    )
    sub = adata[focus & adata.obs["age_group"].isin(["young", "aged", "young_adult", "adult"])].copy()
    if sub.n_obs == 0:
        sub = adata.copy()
    for ct in sub.obs["cell_type_major"].unique()[:8]:
        d = sub[sub.obs["cell_type_major"] == ct]
        if d.n_obs < 50:
            continue
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.violinplot(
            data=d.obs,
            x="time_days",
            y="NPI",
            hue="age_group",
            ax=ax,
            cut=0,
            inner="quartile",
        )
        ax.set_title(f"NPI by age and time — {ct}")
        ax.set_xlabel("Days post-stroke (or sham)")
        fig.tight_layout()
        fig.savefig(out_dir / f"npi_violin_{ct}.png", dpi=150)
        plt.close(fig)


def export_comparison_tables(adata: AnnData, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for cols in [
        ["dataset", "condition"],
        ["age_group", "condition", "time_days"],
        ["cell_type_major", "age_group", "condition"],
    ]:
        if all(c in adata.obs.columns for c in cols):
            tbl = summarize_npi(adata, cols)
            name = "_".join(cols)
            tbl.to_csv(out_dir / f"npi_summary_{name}.csv", index=False)
