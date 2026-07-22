"""CellChat-style circle plots from LIANA ligand–receptor tables."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle

from .lr_analysis import _rank_column


def _edge_strength(df: pd.DataFrame) -> pd.Series:
    """Higher = stronger interaction."""
    rank_col = _rank_column(df)
    if rank_col in df.columns:
        r = pd.to_numeric(df[rank_col], errors="coerce").clip(lower=1e-12)
        return 1.0 / r
    if "lr_means" in df.columns:
        return pd.to_numeric(df["lr_means"], errors="coerce").fillna(0)
    if "lrscore" in df.columns:
        return pd.to_numeric(df["lrscore"], errors="coerce").fillna(0)
    return pd.Series(1.0, index=df.index)


def aggregate_celltype_edges(df: pd.DataFrame, min_strength: float = 0.0) -> pd.DataFrame:
    """Sum interaction strength for each source → target cell-type pair."""
    d = df.copy()
    d["strength"] = _edge_strength(d)
    agg = (
        d.groupby(["source", "target"], observed=True)["strength"]
        .sum()
        .reset_index()
        .sort_values("strength", ascending=False)
    )
    if min_strength > 0:
        agg = agg[agg["strength"] >= min_strength]
    return agg


def _bezier_arc(
    p0: tuple[float, float],
    p1: tuple[float, float],
    rad0: float,
    rad1: float,
    n_pts: int = 50,
) -> np.ndarray:
    """Quadratic Bezier between two points on a circle (CellChat-style chord)."""
    x0, y0 = p0
    x1, y1 = p1
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    bulge = 0.35 * math.hypot(x1 - x0, y1 - y0)
    cx, cy = - (y1 - y0), (x1 - x0)
    norm = math.hypot(cx, cy) or 1.0
    ctrl = (mx + bulge * cx / norm, my + bulge * cy / norm)
    t = np.linspace(0, 1, n_pts)
    pts = np.column_stack(
        [
            (1 - t) ** 2 * x0 + 2 * (1 - t) * t * ctrl[0] + t**2 * x1,
            (1 - t) ** 2 * y0 + 2 * (1 - t) * t * ctrl[1] + t**2 * y1,
        ]
    )
    if rad0 > 0 or rad1 > 0:
        v0 = pts[1] - pts[0]
        v0 = v0 / (np.linalg.norm(v0) + 1e-9)
        pts[0] = pts[0] + v0 * rad0
        v1 = pts[-2] - pts[-1]
        v1 = v1 / (np.linalg.norm(v1) + 1e-9)
        pts[-1] = pts[-1] + v1 * rad1
    return pts


def plot_cellchat_circle(
    df: pd.DataFrame,
    out_path: Path,
    title: str = "Cell–cell communication (LIANA / CellChatDB)",
    top_n_edges: int = 40,
    cell_counts: dict[str, int] | None = None,
    focus_only: bool = False,
    figsize: tuple[float, float] = (10, 10),
) -> None:
    """
    CellChat-style circle plot: cell types on a ring, curved edges = LR strength.

    Node area ∝ cell count (if provided). Edge width ∝ aggregated LIANA strength.
    """
    d = df.copy()
    if focus_only and "neurorestoration_axis" in d.columns:
        d = d[d["neurorestoration_axis"]]
    if d.empty:
        return

    edges = aggregate_celltype_edges(d)
    edges = edges.head(top_n_edges)
    nodes = sorted(set(edges["source"]) | set(edges["target"]))
    n = len(nodes)
    if n < 2:
        return

    angles = {ct: 2 * math.pi * i / n - math.pi / 2 for i, ct in enumerate(nodes)}
    radius = 1.0
    positions = {ct: (radius * math.cos(angles[ct]), radius * math.sin(angles[ct])) for ct in nodes}

    counts = cell_counts or {}
    max_count = max(counts.values()) if counts else 1
    node_radii = {ct: 0.06 + 0.14 * (counts.get(ct, 1) / max_count) ** 0.5 for ct in nodes}

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_aspect("equal")
    ax.axis("off")

    smax = edges["strength"].max() or 1.0
    cmap = plt.cm.Reds

    for _, row in edges.iterrows():
        s, t = row["source"], row["target"]
        if s not in positions or t not in positions:
            continue
        p0, p1 = positions[s], positions[t]
        r0, r1 = node_radii[s], node_radii[t]
        pts = _bezier_arc(p0, p1, r0, r1)
        width = 0.5 + 4.0 * (row["strength"] / smax)
        color = cmap(0.3 + 0.7 * row["strength"] / smax)
        ax.plot(
            pts[:, 0],
            pts[:, 1],
            color=color,
            linewidth=width,
            alpha=0.55,
            solid_capstyle="round",
            zorder=1,
        )

    for ct in nodes:
        x, y = positions[ct]
        r = node_radii[ct]
        ax.add_patch(Circle((x, y), r, facecolor="#4a90d9", edgecolor="white", linewidth=1.5, zorder=5))
        label_r = radius + 0.18
        lx = label_r * math.cos(angles[ct])
        ly = label_r * math.sin(angles[ct])
        ha = "left" if lx >= 0 else "right"
        ax.text(lx, ly, ct.replace("_", " "), ha=ha, va="center", fontsize=9, fontweight="bold")

    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.55, 1.55)
    ax.set_title(title, fontsize=11, pad=16)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, smax))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04, shrink=0.5)
    cbar.set_label("Aggregated interaction strength")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_cellchat_circle_from_counts(
    adata,
    df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Generate full and neurorestoration-focus circle plots."""
    counts = adata.obs["cell_type_major"].value_counts().to_dict()
    plot_cellchat_circle(
        df,
        out_dir / "lr_cellchat_circle_all.png",
        title="Ligand–receptor network (LIANA consensus, top edges)",
        cell_counts=counts,
        top_n_edges=45,
    )
    plot_cellchat_circle(
        df,
        out_dir / "lr_cellchat_circle_neurorestoration.png",
        title="Neurorestoration-focused LR network",
        cell_counts=counts,
        top_n_edges=35,
        focus_only=True,
    )
