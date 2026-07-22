"""NPI validation: null modules, permutation, diagnostics, inferential tests."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from scipy import stats

from .gene_symbols import resolve_genes_to_varnames
from .npi import compute_npi, load_gene_modules

ROOT = Path(__file__).resolve().parents[1]

# Canonical oligodendrocyte / remyelination markers (Emery & Lu, Nat Rev Neurosci 2015; Keough & Yong, 2023 reviews)
LITERATURE_REMYELINATION = [
    "Mbp", "Mog", "Plp1", "Cnp", "Mag", "Opalin", "Pdgfra", "Sox10", "Olig1", "Olig2",
    "Gpr17", "Claudin11", "Ugt8a", "Ermn",
]
MODULE_COLS_CROSS_SPECIES = [
    "npi_angiogenesis",
    "npi_remyelination",
    "npi_prorepair_immune",
    "npi_anti_inflammatory",
]


def pseudobulk_table(adata: AnnData, group_cols: list[str]) -> pd.DataFrame:
    if "sample_id" not in adata.obs.columns:
        adata.obs["sample_id"] = adata.obs.index.astype(str)
    cols = list(dict.fromkeys(["sample_id"] + [c for c in group_cols if c in adata.obs.columns]))
    return (
        adata.obs.groupby(cols, observed=True)["NPI"]
        .agg(mean_npi="mean", median_npi="median", n_cells="count")
        .reset_index()
    )


def _mannwhitney_report(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return {"n_a": int(len(a)), "n_b": int(len(b)), "error": "insufficient samples"}
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    delta = float(np.mean(a) - np.mean(b))
    pooled = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    d = delta / pooled if pooled > 0 else np.nan
    return {
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "delta_mean": delta,
        "cohens_d": float(d),
        "U": float(u),
        "p_value": float(p),
    }


def bootstrap_mean_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 1) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return {}
    diffs = [float(np.mean(rng.choice(a, len(a), replace=True)) - np.mean(rng.choice(b, len(b), replace=True))) for _ in range(n_boot)]
    diffs = np.array(diffs)
    return {
        "boot_mean_delta": float(np.mean(diffs)),
        "ci95_low": float(np.percentile(diffs, 2.5)),
        "ci95_high": float(np.percentile(diffs, 97.5)),
    }


def inferential_npi_tests(adata: AnnData) -> list[dict[str, Any]]:
    pb = pseudobulk_table(adata, ["dataset", "condition", "age_group", "time_days", "cell_type_major"])
    tests: list[dict[str, Any]] = []

    def _run(name: str, ma: pd.Series, mb: pd.Series) -> None:
        rep = _mannwhitney_report(pb.loc[ma, "mean_npi"].to_numpy(), pb.loc[mb, "mean_npi"].to_numpy())
        rep.update(bootstrap_mean_diff(pb.loc[ma, "mean_npi"].to_numpy(), pb.loc[mb, "mean_npi"].to_numpy()))
        rep["contrast"] = name
        tests.append(rep)

    g233 = pb["dataset"] == "GSE233813"
    g174 = pb["dataset"] == "GSE174574"
    _run(
        "GSE233813_adult_sham_vs_stroke_d7",
        g233 & (pb["age_group"] == "adult") & (pb["condition"] == "sham"),
        g233 & (pb["age_group"] == "adult") & (pb["time_days"] == 7),
    )
    _run(
        "GSE174574_youngadult_EC_sham_vs_stroke",
        g174 & (pb["cell_type_major"] == "endothelial") & (pb["age_group"] == "young_adult") & (pb["condition"] == "sham"),
        g174 & (pb["cell_type_major"] == "endothelial") & (pb["age_group"] == "young_adult") & (pb["condition"] == "stroke"),
    )
    _run(
        "GSE174574_youngadult_microglia_sham_vs_stroke",
        g174 & (pb["cell_type_major"] == "microglia") & (pb["age_group"] == "young_adult") & (pb["condition"] == "sham"),
        g174 & (pb["cell_type_major"] == "microglia") & (pb["age_group"] == "young_adult") & (pb["condition"] == "stroke"),
    )
    sham_d0 = (pb["condition"] == "sham") & (pb["time_days"] == 0)
    stroke_d7 = (pb["condition"] == "stroke") & (pb["time_days"] == 7)
    if sham_d0.sum() >= 3 and stroke_d7.sum() >= 3:
        _run("mouse_pseudobulk_sham_d0_vs_stroke_d7", sham_d0, stroke_d7)
    return tests


def null_random_modules(
    adata: AnnData,
    n_iter: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare real module scores vs random gene sets of matched sizes."""
    cfg = load_gene_modules()
    rng = np.random.default_rng(seed)
    expressed = adata.var_names.astype(str).tolist()
    if len(expressed) < 50:
        return {"error": "too few genes"}

    ad = adata.copy()
    if "counts" in ad.layers:
        ad.X = ad.layers["counts"].copy()
    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)

    results: dict[str, Any] = {"modules": {}, "n_iter": n_iter}
    sub = ad[ad.obs["dataset"] == "GSE233813"].copy() if "dataset" in ad.obs.columns else ad
    if "time_days" not in sub.obs.columns or sub.n_obs < 500:
        sub = ad

    time = pd.to_numeric(sub.obs["time_days"], errors="coerce")
    valid = time.notna()
    time_v = time[valid].to_numpy()

    for mod_name, genes in cfg["modules"].items():
        use = [g for g in genes if g in sub.var_names]
        n_genes = len(use)
        if n_genes < 3:
            continue
        real_key = f"randtest_{mod_name}"
        sc.tl.score_genes(sub, gene_list=use, score_name=real_key, use_raw=False)
        real_r, _ = stats.spearmanr(sub.obs.loc[valid, real_key], time_v)

        null_rs = []
        for _ in range(n_iter):
            pick = rng.choice(expressed, size=n_genes, replace=False).tolist()
            key = "_null"
            sc.tl.score_genes(sub, gene_list=pick, score_name=key, use_raw=False)
            r, _ = stats.spearmanr(sub.obs.loc[valid, key], time_v)
            if np.isfinite(r):
                null_rs.append(float(r))
        null_rs = np.array(null_rs)
        results["modules"][mod_name] = {
            "n_genes": n_genes,
            "real_spearman_vs_time": float(real_r) if np.isfinite(real_r) else None,
            "null_mean": float(np.mean(null_rs)),
            "null_std": float(np.std(null_rs)),
            "null_95th_percentile": float(np.percentile(null_rs, 95)),
            "real_exceeds_null_95pct": bool(np.isfinite(real_r) and real_r > np.percentile(null_rs, 95)),
        }
    return results


def _score_gene_panel(ad: AnnData, genes: list[str], score_name: str) -> None:
    sc.tl.score_genes(ad, gene_list=genes, score_name=score_name, use_raw=False)


def literature_module_correlation(adata: AnnData, *, min_genes: int = 3) -> dict[str, Any]:
    """
    External remyelination panel vs NPI (HVG atlas: partial gene overlap expected).

    Also scores the project remyelination module genes present in var_names for comparison.
    """
    ad = adata.copy()
    if "counts" in ad.layers:
        ad.X = ad.layers["counts"].copy()
    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)

    out: dict[str, Any] = {
        "atlas_n_features": int(ad.n_vars),
        "min_genes_required": min_genes,
        "panels": {},
        "correlations": {},
        "rationale": (
            "Literature oligodendrocyte markers provide an independent remyelination axis; "
            "on a 3,000-HVG integrated atlas only a subset of symbols is present—scores use "
            "all matched genes (>=3) and report missing symbols explicitly."
        ),
    }

    try:
        lit_genes, lit_missing, lit_map = resolve_genes_to_varnames(
            ad, LITERATURE_REMYELINATION, min_genes=min_genes
        )
    except ValueError as exc:
        return {"error": str(exc), **out}

    _score_gene_panel(ad, lit_genes, "lit_remyelination")
    out["panels"]["literature_remyelination"] = {
        "n_matched": len(lit_genes),
        "n_requested": len(LITERATURE_REMYELINATION),
        "genes_used": lit_genes,
        "genes_missing": lit_missing,
        "symbol_to_var": lit_map,
    }

    cfg = load_gene_modules()
    try:
        cfg_genes, cfg_missing, cfg_map = resolve_genes_to_varnames(
            ad, cfg["modules"]["remyelination"], min_genes=min_genes
        )
        _score_gene_panel(ad, cfg_genes, "cfg_remyelination")
        out["panels"]["config_remyelination_hvg"] = {
            "n_matched": len(cfg_genes),
            "genes_used": cfg_genes,
            "genes_missing": cfg_missing,
            "symbol_to_var": cfg_map,
        }
    except ValueError as exc:
        out["panels"]["config_remyelination_hvg"] = {"error": str(exc)}

    if "dataset" in ad.obs.columns:
        sub = ad[ad.obs["dataset"] == "GSE233813"]
        time = pd.to_numeric(sub.obs["time_days"], errors="coerce")
        m = time.notna()
        if m.sum() >= 5:
            r, p = stats.spearmanr(sub.obs.loc[m, "lit_remyelination"], time.loc[m])
            out["correlations"]["lit_vs_GSE233813_time"] = {
                "spearman_r": float(r),
                "p_value": float(p),
                "n_cells": int(m.sum()),
            }
            if "cfg_remyelination" in ad.obs.columns:
                r_cfg, p_cfg = stats.spearmanr(sub.obs.loc[m, "cfg_remyelination"], time.loc[m])
                out["correlations"]["cfg_remy_vs_GSE233813_time"] = {
                    "spearman_r": float(r_cfg),
                    "p_value": float(p_cfg),
                }

    r2, p2 = stats.spearmanr(ad.obs["lit_remyelination"], ad.obs["NPI"])
    out["correlations"]["lit_vs_NPI_all_cells"] = {"spearman_r": float(r2), "p_value": float(p2)}
    ol = ad[ad.obs["cell_type_major"] == "oligodendrocyte"]
    if ol.n_obs > 100:
        r3, p3 = stats.spearmanr(ol.obs["lit_remyelination"], ol.obs["NPI"])
        out["correlations"]["lit_vs_NPI_oligodendrocyte"] = {
            "spearman_r": float(r3),
            "p_value": float(p3),
            "n_cells": int(ol.n_obs),
        }
        if "npi_remyelination" in ol.obs.columns:
            r4, p4 = stats.spearmanr(ol.obs["lit_remyelination"], ol.obs["npi_remyelination"])
            out["correlations"]["lit_vs_npi_remyelination_module_oligo"] = {
                "spearman_r": float(r4),
                "p_value": float(p4),
            }
    return out


def oligodendrocyte_diagnostic(adata: AnnData) -> dict[str, Any]:
    ol = adata[adata.obs["cell_type_major"] == "oligodendrocyte"].copy()
    if ol.n_obs == 0:
        return {"error": "no oligodendrocytes"}
    by_ds = (
        ol.obs.groupby("dataset", observed=True)["NPI"]
        .agg(["mean", "median", "std", "count"])
        .reset_index()
        .to_dict(orient="records")
    )
    # remyelination module alone vs composite NPI
    mod_r = np.nan
    if "npi_remyelination" in ol.obs.columns:
        mod_r, _ = stats.spearmanr(ol.obs["npi_remyelination"], ol.obs["NPI"])
    return {
        "n_cells": int(ol.n_obs),
        "overall_mean": float(ol.obs["NPI"].mean()),
        "overall_median": float(ol.obs["NPI"].median()),
        "by_dataset": by_ds,
        "spearman_remyelination_module_vs_NPI": float(mod_r) if np.isfinite(mod_r) else None,
        "note": "High NPI in oligodendrocytes is driven primarily by remyelination module weighting (0.55); check batch-specific means.",
    }


def _module_vector(row: pd.Series, cols: list[str]) -> np.ndarray:
    v = row[cols].astype(float).to_numpy()
    if np.any(~np.isfinite(v)):
        v = v[np.isfinite(v)]
    return v


def cross_species_concordance(cs_path: Path, *, n_perm: int = 5000, seed: int = 42) -> dict[str, Any]:
    """
    Pre-specified cross-species module-profile concordance (descriptive cohorts).

    Primary: Spearman + cosine similarity of four NPI module scores (axon module absent in CSV)
    between mouse_stroke_d7 and rat_stroke_severe.

    Secondary: delta profiles (stroke minus sham) concordance; permutation null across
    random mouse×rat group pairings.
    """
    cs = pd.read_csv(cs_path)
    mouse = cs[cs["species"] == "mouse"].set_index("group_label")
    rat = cs[cs["species"] == "rat"].set_index("group_label")
    mod_cols = [c for c in MODULE_COLS_CROSS_SPECIES if c in cs.columns]
    if len(mod_cols) < 3:
        return {"error": "insufficient module columns in cross_species CSV"}

    def prof(df: pd.DataFrame, label: str) -> np.ndarray:
        return _module_vector(df.loc[label], mod_cols)

    m_d7 = prof(mouse, "mouse_stroke_d7")
    r_sev = prof(rat, "rat_stroke_severe")
    m_sham = prof(mouse, "mouse_sham_d0")
    r_sham = prof(rat, "rat_sham_d2")

    spearman_primary, p_spearman = stats.spearmanr(m_d7, r_sev)
    pearson_primary, p_pearson = stats.pearsonr(m_d7, r_sev) if np.std(m_d7) > 1e-12 and np.std(r_sev) > 1e-12 else (np.nan, np.nan)
    cos_num = float(np.dot(m_d7, r_sev))
    cos_den = float(np.linalg.norm(m_d7) * np.linalg.norm(r_sev))
    cosine_sim = cos_num / cos_den if cos_den > 0 else np.nan

    delta_mouse = m_d7 - m_sham
    delta_rat = r_sev - r_sham
    spearman_delta, p_delta = stats.spearmanr(delta_mouse, delta_rat)

    # Permutation: random mouse group vs random rat group module-profile Spearman
    rng = np.random.default_rng(seed)
    mouse_labels = mouse.index.tolist()
    rat_labels = rat.index.tolist()
    null_rs = []
    for _ in range(n_perm):
        mi = rng.choice(mouse_labels)
        ri = rng.choice(rat_labels)
        a = prof(mouse, mi)
        b = prof(rat, ri)
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            continue
        r_null, _ = stats.spearmanr(a, b)
        if np.isfinite(r_null):
            null_rs.append(float(r_null))
    null_rs = np.array(null_rs)
    perm_p = float((null_rs >= spearman_primary).mean()) if len(null_rs) else np.nan

    npi_mouse = float(mouse.loc["mouse_stroke_d7", "NPI"])
    npi_rat = float(rat.loc["rat_stroke_severe", "NPI"])

    return {
        "design": {
            "primary_contrast": "mouse_stroke_d7 vs rat_stroke_severe module vector",
            "secondary_contrast": "delta(stroke) - delta(sham) module vectors",
            "module_columns": mod_cols,
            "n_permutations": n_perm,
            "note": "Not a matched experiment; tests geometric similarity of group-mean module scores only.",
        },
        "headline_NPI_mouse_d7": npi_mouse,
        "headline_NPI_rat_severe": npi_rat,
        "NPI_absolute_difference": float(abs(npi_mouse - npi_rat)),
        "primary_module_profile": {
            "spearman_r": float(spearman_primary),
            "spearman_p": float(p_spearman),
            "pearson_r": float(pearson_primary) if np.isfinite(pearson_primary) else None,
            "cosine_similarity": float(cosine_sim) if np.isfinite(cosine_sim) else None,
            "permutation_p_vs_random_pairs": perm_p,
            "null_spearman_mean": float(np.mean(null_rs)) if len(null_rs) else None,
            "null_spearman_95th": float(np.percentile(null_rs, 95)) if len(null_rs) else None,
        },
        "secondary_delta_profile": {
            "spearman_r": float(spearman_delta),
            "spearman_p": float(p_delta),
            "mouse_delta_modules": {mod_cols[i]: float(delta_mouse[i]) for i in range(len(mod_cols))},
            "rat_delta_modules": {mod_cols[i]: float(delta_rat[i]) for i in range(len(mod_cols))},
        },
        "legacy_pearson_all_columns_including_NPI": None,
    }


def run_full_validation(atlas_path: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    adata = sc.read_h5ad(atlas_path)
    if "NPI" not in adata.obs.columns:
        adata = compute_npi(adata)

    report: dict[str, Any] = {}
    report["inferential_tests"] = inferential_npi_tests(adata)
    pd.DataFrame(report["inferential_tests"]).to_csv(out_dir / "npi_inferential_tests.csv", index=False)

    report["null_random_modules"] = null_random_modules(adata, n_iter=80)
    report["literature_module"] = literature_module_correlation(adata)
    report["oligodendrocyte_diagnostic"] = oligodendrocyte_diagnostic(adata)

    cs_path = ROOT / "results" / "cross_species" / "cross_species_module_scores.csv"
    if cs_path.exists():
        from .npi_external_validation import cross_species_hypothesis_test

        cs_rep = cross_species_hypothesis_test(cs_path)
        report["cross_species_hypothesis"] = cs_rep
        report["cross_species_concordance"] = cs_rep  # backward-compatible key
        prim = cs_rep.get("primary_module_profile", {})
        flat = {
            "spearman_r": prim.get("spearman_r"),
            "spearman_p": prim.get("spearman_p"),
            "cosine_similarity": prim.get("cosine_similarity"),
            "permutation_p": prim.get("permutation_p_vs_random_pairs"),
            "delta_spearman_r": cs_rep.get("secondary_delta_profile", {}).get("spearman_r"),
            "NPI_mouse_d7": cs_rep.get("headline_NPI_mouse_d7"),
            "NPI_rat_severe": cs_rep.get("headline_NPI_rat_severe"),
        }
        pd.DataFrame([flat]).to_csv(out_dir / "cross_species_concordance_summary.csv", index=False)

    lit = report.get("literature_module", {})
    panel = lit.get("panels", {}).get("literature_remyelination", {})
    if panel.get("genes_used"):
        pd.DataFrame(
            [
                {
                    "panel": "literature_remyelination",
                    "genes_used": ";".join(panel["genes_used"]),
                    "genes_missing": ";".join(panel.get("genes_missing", [])),
                    **{
                        k: v.get("spearman_r")
                        for k, v in lit.get("correlations", {}).items()
                        if isinstance(v, dict) and "spearman_r" in v
                    },
                }
            ]
        ).to_csv(out_dir / "literature_module_validation.csv", index=False)

    (out_dir / "npi_validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
