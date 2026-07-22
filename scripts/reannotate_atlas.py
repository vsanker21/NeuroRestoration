#!/usr/bin/env python3
"""Re-run annotation, NPI, and exports on an existing integrated atlas."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import scanpy as sc

from neurorestoration.annotate import assign_major_cell_types
from neurorestoration.compare import export_comparison_tables, plot_npi_by_age_time
from neurorestoration.npi import compute_npi

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "mouse_atlas"


def main() -> None:
    atlas = sc.read_h5ad(OUT / "mouse_integrated_atlas.h5ad")
    atlas = assign_major_cell_types(atlas)
    atlas = compute_npi(atlas)
    atlas.write_h5ad(OUT / "mouse_integrated_atlas.h5ad")
    atlas.obs.to_csv(OUT / "cell_metadata.csv")
    sc.pl.umap(
        atlas,
        color=["dataset", "cell_type_major", "NPI"],
        wspace=0.35,
        show=False,
    )
    plt.savefig(OUT / "figures" / "umap_celltypes.png", bbox_inches="tight", dpi=150)
    plt.close()
    export_comparison_tables(atlas, OUT / "tables")
    plot_npi_by_age_time(atlas, OUT / "figures")
    print(atlas.obs["cell_type_major"].value_counts())


if __name__ == "__main__":
    main()
