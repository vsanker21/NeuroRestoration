"""GSE208605 bulk RNA-seq: RI module scoring and stroke vs control (Rust et al., Front Immunol 2022)."""
from __future__ import annotations

import gzip
import json
import re
import shutil
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .cache_paths import external_data_root
from .recovery_index import load_recovery_index_config

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "public_validation" / "GSE208605_bulk"
LOCAL_INPUT = Path.home() / "Downloads"


def _cohort_dir() -> Path:
    return external_data_root() / "geo" / "immunodeficient_stroke_bulk"


def ingest_from_local() -> Path | None:
    """Copy GSE208605_RAW.tar or extracted counts from a local home folder if present."""
    dest = _cohort_dir()
    dest.mkdir(parents=True, exist_ok=True)
    copied = False
    for pat in ("*208605*RAW*.tar", "*GSE208605*RAW*.tar", "GSE208605_RAW.tar"):
        for src in LOCAL_INPUT.glob(pat):
            dst = dest / src.name
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                shutil.copy2(src, dst)
                copied = True
    ext = dest / "extracted"
    ext.mkdir(exist_ok=True)
    for src in LOCAL_INPUT.rglob("GSM*_Imm2*.txt.gz"):
        dst = ext / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
            copied = True
    for src in LOCAL_INPUT.rglob("GSM*_TF_*.txt.gz"):
        dst = ext / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
            copied = True
    tar = dest / "GSE208605_RAW.tar"
    if tar.exists() and not any(ext.glob("GSM*.txt.gz")):
        import tarfile

        with tarfile.open(tar) as tf:
            tf.extractall(ext)
        copied = True
    return dest if copied or tar.exists() or any(ext.glob("GSM*.txt.gz")) else None


def _ensure_soft(dest: Path) -> Path:
    soft = dest / "GSE208605_family.soft.gz"
    if not soft.exists():
        import urllib.request

        url = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE208nnn/GSE208605/soft/GSE208605_family.soft.gz"
        urllib.request.urlretrieve(url, soft)
    return soft


def parse_sample_metadata(dest: Path) -> pd.DataFrame:
    soft = _ensure_soft(dest)
    with gzip.open(soft, "rt", errors="replace") as f:
        text = f.read()
    rows: list[dict[str, str]] = []
    for m in re.finditer(r"\^SAMPLE = (GSM\d+)(.*?)(?=^\^SAMPLE =|\Z)", text, re.S | re.M):
        gsm = m.group(1)
        block = m.group(2)
        title = re.search(r"!Sample_title = (.+)", block)
        chars = re.findall(r"!Sample_characteristics_ch1 = (.+)", block)
        d: dict[str, str] = {"gsm": gsm, "sample_id": title.group(1).strip() if title else gsm}
        for c in chars:
            if ":" in c:
                k, v = c.split(":", 1)
                d[k.strip()] = v.strip()
        rows.append(d)
    return pd.DataFrame(rows)


def _load_count_files(extract_dir: Path) -> pd.DataFrame:
    files = sorted(extract_dir.glob("GSM*.txt.gz"))
    if not files:
        raise FileNotFoundError(f"No GSM count files in {extract_dir}")
    series: dict[str, pd.Series] = {}
    for fp in files:
        gsm = fp.name.split("_")[0]
        df = pd.read_csv(fp, sep="\t")
        id_col = df.columns[0]
        val_col = df.columns[1]
        series[gsm] = df.set_index(id_col)[val_col].astype(float)
    return pd.DataFrame(series)


def _ensembl_to_symbol(ensembl_ids: list[str]) -> dict[str, str]:
    import mygene

    mg = mygene.MyGeneInfo()
    out: dict[str, str] = {}
    chunk = 900
    for i in range(0, len(ensembl_ids), chunk):
        batch = ensembl_ids[i : i + chunk]
        res = mg.querymany(batch, scopes="ensembl.gene", fields="symbol", species="mouse", as_dataframe=True)
        if res is None or res.empty:
            continue
        for eid, row in res.iterrows():
            sym = row.get("symbol") if hasattr(row, "get") else None
            if isinstance(sym, str) and sym and not sym.startswith("ENSMUSG"):
                out[str(eid)] = sym
    return out


def _to_symbol_matrix(counts: pd.DataFrame) -> pd.DataFrame:
    mapping = _ensembl_to_symbol(counts.index.astype(str).tolist())
    counts = counts.copy()
    counts["symbol"] = counts.index.map(lambda x: mapping.get(str(x)))
    counts = counts.dropna(subset=["symbol"])
    counts = counts.groupby("symbol").sum(numeric_only=True)
    return counts


def _log_cpm(counts: pd.DataFrame) -> pd.DataFrame:
    lib = counts.sum(axis=0).replace(0, np.nan)
    cpm = counts.div(lib, axis=1) * 1e6
    return np.log2(cpm + 1.0)


def score_bulk_ri(log_expr: pd.DataFrame) -> pd.DataFrame:
    """Per-sample bulk RI using locked module_weights_default (no cell-type layer in bulk)."""
    cfg = load_recovery_index_config()
    modules = cfg["modules"]
    weights = cfg["module_weights_default"]
    sym_upper = {str(g).upper(): g for g in log_expr.index}
    rows: list[dict[str, Any]] = []
    for col in log_expr.columns:
        mod_scores: dict[str, float] = {}
        for mod, genes in modules.items():
            present = [sym_upper[g.upper()] for g in genes if g.upper() in sym_upper]
            if len(present) < 3:
                mod_scores[mod] = np.nan
            else:
                mod_scores[mod] = float(log_expr.loc[present, col].mean())
        wsum = 0.0
        score = 0.0
        for mod, w in weights.items():
            if mod in mod_scores and np.isfinite(mod_scores[mod]):
                score += float(w) * mod_scores[mod]
                wsum += float(w)
        ri = score / wsum if wsum > 0 else np.nan
        rows.append({"gsm": col, **{f"ri_{k}": v for k, v in mod_scores.items()}, "ri_bulk": ri})
    return pd.DataFrame(rows)


def _mannwhitney(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return {"n_a": len(a), "n_b": len(b), "error": "insufficient n"}
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "delta_mean": float(np.mean(a) - np.mean(b)),
        "U": float(u),
        "p_value": float(p),
    }


def run_analysis(dest: Path | None = None) -> dict[str, Any]:
    dest = dest or _cohort_dir()
    ingest_from_local()
    extract = dest / "extracted"
    if not any(extract.glob("GSM*.txt.gz")):
        tar = dest / "GSE208605_RAW.tar"
        if tar.exists():
            import tarfile

            extract.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tar) as tf:
                tf.extractall(extract)
    meta = parse_sample_metadata(dest)
    counts = _load_count_files(extract)
    log_expr = _to_symbol_matrix(counts)
    log_expr = _log_cpm(log_expr)
    ri_df = score_bulk_ri(log_expr)
    merged = meta.merge(ri_df, on="gsm", how="inner")

    # Imm2 = 21 dpi photothrombotic pathology cohort (main supplementary analysis)
    imm2 = merged[merged["sample_id"].str.startswith("Imm2")].copy()
    stroke = imm2[imm2["treatment"] == "Stroke"]["ri_bulk"].to_numpy()
    ctrl = imm2[imm2["treatment"] == "Ctrl"]["ri_bulk"].to_numpy()
    imm2_test = _mannwhitney(stroke, ctrl)

    # Module coverage on bulk (full transcriptome)
    cfg = load_recovery_index_config()
    sym_set = {str(x).upper() for x in log_expr.index}
    coverage = {}
    for mod, genes in cfg["modules"].items():
        present = [g for g in genes if g.upper() in sym_set]
        coverage[mod] = {"n_present": len(present), "n_total": len(genes), "genes_present": present}

    OUT.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUT / "GSE208605_sample_ri_scores.csv", index=False)
    log_expr.to_csv(OUT / "GSE208605_log_cpm_symbol.csv")

    # Figure: stroke vs ctrl bulk RI (Imm2)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    if len(stroke) and len(ctrl):
        ax.boxplot([ctrl, stroke], labels=["Ctrl", "Stroke"])
        ax.set_ylabel("Bulk RI (locked modules)")
        ax.set_title(f"GSE208605 Imm2 (21 dpi)\nMann–Whitney p={imm2_test.get('p_value', float('nan')):.3f}")
    ax.text(0.5, -0.22, "Bulk RNA — NOT scRNA RI; rotarod not in GEO per sample", transform=ax.transAxes, ha="center", fontsize=8, color="darkred")

    ax2 = axes[1]
    mods = list(coverage.keys())
    fracs = [coverage[m]["n_present"] / coverage[m]["n_total"] for m in mods]
    ax2.bar(mods, fracs, color="steelblue", edgecolor="k")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Gene coverage (bulk)")
    ax2.set_title("RI module coverage (full bulk transcriptome)")
    plt.setp(ax2.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(OUT / "GSE208605_bulk_ri_stroke_vs_ctrl.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    report: dict[str, Any] = {
        "dataset": "GSE208605",
        "citation": "Rust et al., Front Immunol 2022; photothrombotic stroke 21 dpi; immunodeficient models",
        "n_samples_total": int(len(merged)),
        "n_imm2_samples": int(len(imm2)),
        "module_coverage_bulk": coverage,
        "imm2_stroke_vs_ctrl_ri_bulk": imm2_test,
        "linkable_to_osf_primary_endpoint": False,
        "primary_endpoint_reason": (
            "Rotarod/mNSS measured in publication but not deposited per GSM in GEO; "
            "bulk whole-brain RI is not the preregistered scRNA per-animal RI aggregation."
        ),
        "interpretation": (
            "Exploratory bulk validation: locked RI modules are scoreable on independent RNA-seq. "
            "Stroke vs control comparison is descriptive; does not validate RI vs functional recovery."
        ),
        "figure": str(OUT / "GSE208605_bulk_ri_stroke_vs_ctrl.png"),
        "scores_csv": str(OUT / "GSE208605_sample_ri_scores.csv"),
    }
    (OUT / "GSE208605_BULK_ANALYSIS_REPORT.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report
