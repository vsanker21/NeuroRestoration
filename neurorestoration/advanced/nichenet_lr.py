"""NicheNet-style ligand activity for LIANA sender→receiver axes."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData

ROOT = Path(__file__).resolve().parents[2]
NICHENET_DIR = ROOT / "data" / "nichenet_prior"
MOUSE_PARQUET = NICHENET_DIR / "ligand_target_matrix_mouse.parquet"
MOUSE_RDS = NICHENET_DIR / "ligand_target_matrix_mouse.rds"
# Legacy paths (human matrix from Zenodo 3260758 — do not use for mouse scRNA-seq)
LEGACY_PARQUET = NICHENET_DIR / "ligand_target_matrix.parquet"
LEGACY_RDS = NICHENET_DIR / "ligand_target_matrix.rds"
MOUSE_RDS_URL = (
    "https://zenodo.org/records/7074291/files/ligand_target_matrix_nsga2r_final_mouse.rds"
)


def _read_rds(path: Path, cache_parquet: Path | None = None) -> pd.DataFrame | None:
    try:
        import pyreadr

        res = pyreadr.read_r(str(path))
        df = next(iter(res.values()))
        df.index = df.index.astype(str)
        df.columns = df.columns.astype(str)
        if cache_parquet is not None:
            try:
                df.to_parquet(cache_parquet, compression="zstd")
            except Exception:
                pass
        return df
    except Exception:
        return None


def _load_ligand_target_mouse() -> pd.DataFrame | None:
    """Load mouse NicheNet ligand×target matrix (rows = ligands, columns = targets)."""
    if MOUSE_PARQUET.exists():
        lt = pd.read_parquet(MOUSE_PARQUET)
        if lt.index.name is None and len(lt.columns) and lt.columns[0] in lt.index:
            pass
        return lt
    if MOUSE_RDS.exists():
        return _read_rds(MOUSE_RDS, MOUSE_PARQUET)
    if LEGACY_PARQUET.exists():
        lt = pd.read_parquet(LEGACY_PARQUET)
        # Human prior uses ALL-CAPS symbols; mouse atlas will not match.
        if lt.index.astype(str).str.match(r"^[A-Z0-9-]+$").mean() > 0.8:
            return None
        return lt
    if LEGACY_RDS.exists():
        df = _read_rds(LEGACY_RDS, None)
        if df is not None and df.index.astype(str).str.match(r"^[A-Z0-9-]+$").mean() > 0.8:
            return None
        return df
    return None


def _ensure_nichenet_matrices() -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """
    Return (ligand_target_matrix, optional_lr_matrix).

    Priority: Parquet (fast) → official RDS via pyreadr → legacy CSV URL → minimal fallback.
    """
    NICHENET_DIR.mkdir(parents=True, exist_ok=True)
    lt = _load_ligand_target_mouse()
    if lt is not None:
        return lt, None

    if not MOUSE_RDS.exists():
        try:
            urlretrieve(MOUSE_RDS_URL, MOUSE_RDS)
            lt = _read_rds(MOUSE_RDS, MOUSE_PARQUET)
            if lt is not None:
                return lt, None
        except Exception:
            pass
    return _fallback_prior()


def _fallback_prior() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Minimal prior from config LR focus pairs if no full matrix is available."""
    path = ROOT / "config" / "lr_neurorestoration.json"
    pairs = json.loads(path.read_text(encoding="utf-8"))["focus_interactions"]
    rows = {}
    for lig, rec in pairs:
        rows[lig] = {lig: 1.0, rec: 0.5}
    return pd.DataFrame(rows).T.fillna(0), pd.DataFrame()


def _expressed_genes(adata: AnnData, min_pct: float = 0.10) -> set[str]:
    sc.pp.filter_genes(adata, min_cells=int(min_pct * adata.n_obs))
    return set(adata.var_names.astype(str))


def run_nichenet_axis(
    adata: AnnData,
    sender: str,
    receiver: str,
    out_path: Path,
    ligands_from_liana: list[str] | None = None,
    top_n_ligands: int = 20,
    top_n_targets: int = 100,
) -> pd.DataFrame:
    """
    Rank sender ligands by alignment of NicheNet ligand–target weights with receiver DE (stroke vs sham).

    With the full Browaeys et al. matrix, this matches NicheNet’s ligand activity logic (Pearson r
    between regulatory potential and pseudo-bulk logFC proxy); with fallback, interpret as exploratory.
    """
    lt_mat, _lr_mat = _ensure_nichenet_matrices()
    if MOUSE_PARQUET.exists() or MOUSE_RDS.exists():
        prior_source = "zenodo_7074291_mouse_parquet"
    elif LEGACY_PARQUET.exists() or LEGACY_RDS.exists():
        prior_source = "legacy_human_rds_not_used_for_mouse"
    else:
        prior_source = "config_fallback"

    sub = adata[adata.obs["cell_type_major"].isin([sender, receiver])].copy()
    if sub.raw is not None:
        sub = sub.raw.to_adata()
        sub.obs = adata.obs.loc[sub.obs_names].copy()

    send = sub[sub.obs["cell_type_major"] == sender]
    recv = sub[sub.obs["cell_type_major"] == receiver]
    if send.n_obs < 50 or recv.n_obs < 50:
        raise ValueError(f"Insufficient {sender}/{receiver} cells")

    exp_send = _expressed_genes(send, min_pct=0.05)
    exp_recv = _expressed_genes(recv, min_pct=0.05)
    ligands = [g for g in lt_mat.index.astype(str) if g in exp_send]
    if ligands_from_liana:
        ligands = [g for g in ligands_from_liana if g in lt_mat.index.astype(str)] + ligands
        ligands = list(dict.fromkeys(ligands))[: max(top_n_ligands, 50)]

    cond = recv.obs["condition"].astype(str).str.lower()
    if cond.str.contains("stroke").any() and cond.str.contains("sham").any():
        g1 = recv[cond.str.contains("stroke")].obs_names
        g0 = recv[cond.str.contains("sham")].obs_names
    else:
        g1 = recv.obs_names[: recv.n_obs // 2]
        g0 = recv.obs_names[recv.n_obs // 2 :]

    genes = np.array(sorted(exp_recv))
    recv_sub = recv[:, genes].copy()
    X = recv_sub.X
    if hasattr(X, "toarray"):
        X = X.toarray()
    mean1 = np.asarray(X[recv_sub.obs_names.isin(g1)].mean(axis=0)).ravel()
    mean0 = np.asarray(X[recv_sub.obs_names.isin(g0)].mean(axis=0)).ravel()
    de = mean1 - mean0

    results = []
    for lig in ligands[:top_n_ligands]:
        if lig not in lt_mat.index.astype(str):
            continue
        row = lt_mat.loc[lig].reindex(genes).astype(float).fillna(0.0).values
        if row.sum() == 0:
            continue
        score = float(np.corrcoef(row, de)[0, 1]) if de.std() > 0 and row.std() > 0 else 0.0
        top_targets = (
            lt_mat.loc[lig].astype(float).sort_values(ascending=False).head(top_n_targets).index.tolist()
        )
        results.append(
            {
                "sender": sender,
                "receiver": receiver,
                "ligand": lig,
                "activity_score": score,
                "prior_source": prior_source,
                "top_targets": ";".join([str(x) for x in top_targets[:15]]),
            }
        )
    if not results:
        raise ValueError(
            f"No ligands matched the NicheNet prior for {sender}→{receiver}. "
            f"Ensure data/nichenet_prior/ligand_target_matrix_mouse.parquet exists "
            f"(place NicheNet prior matrices under data/nichenet_prior/)."
        )
    df = pd.DataFrame(results).sort_values("activity_score", ascending=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def run_from_liana_hits(
    adata: AnnData,
    liana_csv: Path,
    out_dir: Path,
    axes: list[tuple[str, str]] | None = None,
) -> dict[str, pd.DataFrame]:
    axes = axes or [("microglia", "endothelial"), ("astrocyte", "opc")]
    df_lr = pd.read_csv(liana_csv)
    lig_col = "ligand_complex" if "ligand_complex" in df_lr.columns else "ligand"
    out: dict[str, pd.DataFrame] = {}
    for sender, receiver in axes:
        hits = df_lr[(df_lr["source"] == sender) & (df_lr["target"] == receiver)]
        ligands = hits[lig_col].astype(str).str.split("_").str[0].unique().tolist()[:25]
        key = f"{sender}_to_{receiver}"
        out[key] = run_nichenet_axis(
            adata,
            sender,
            receiver,
            out_dir / f"nichenet_{key}.csv",
            ligands_from_liana=ligands,
        )
    return out
