"""Permutation / bootstrap tests for CellRank fate-probability shifts between age groups."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scanpy as sc

ROOT = Path(__file__).resolve().parents[1]
CR_DIR = ROOT / "results" / "advanced" / "cellrank_palantir"


def _fate_cols(obs: pd.DataFrame) -> list[str]:
    return sorted(
        [c for c in obs.columns if re.fullmatch(r"fate_\d+", str(c))],
        key=lambda x: int(str(x).split("_")[1]),
    )


def _group_means(sub: sc.AnnData, group_col: str, groups: tuple[str, str], fate_cols: list[str]) -> dict[str, np.ndarray]:
    out = {}
    for g in groups:
        m = sub.obs[group_col].astype(str) == g
        if m.sum() < 30:
            raise ValueError(f"Too few cells in group {g}: {m.sum()}")
        out[g] = sub.obs.loc[m, fate_cols].astype(float).mean().to_numpy()
    return out


def fate_shift_permutation(
    h5ad_path: Path,
    group_col: str = "age_group",
    group_a: str = "young_adult",
    group_b: str = "aged",
    n_perm: int = 2000,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    ad = sc.read_h5ad(h5ad_path)
    fate_cols = _fate_cols(ad.obs)
    if not fate_cols:
        return {"error": "no fate_* columns", "path": str(h5ad_path)}

    if group_col not in ad.obs.columns:
        return {"error": f"missing {group_col}", "path": str(h5ad_path)}

    present = set(ad.obs[group_col].astype(str).unique())
    if group_a not in present or group_b not in present:
        alts = [
            ("young_adult", "aged"),
            ("young", "aged"),
            ("adult", "young_adult"),
            ("sham", "stroke"),
        ]
        if "condition" in ad.obs.columns:
            alts.append(("sham", "stroke"))
        for ga, gb in alts:
            if ga in present and gb in present:
                group_a, group_b = ga, gb
                if ga in ("sham", "stroke"):
                    group_col = "condition"
                break
        else:
            return {"error": f"groups not in data: {sorted(present)}", "path": str(h5ad_path)}

    means = _group_means(ad, group_col, (group_a, group_b), fate_cols)
    obs_delta = means[group_a] - means[group_b]
    obs_l1 = float(np.sum(np.abs(obs_delta)))

    rng = np.random.default_rng(seed)
    labels = ad.obs[group_col].astype(str).values
    fates = ad.obs[fate_cols].astype(float).to_numpy()
    perm_l1 = []
    for _ in range(n_perm):
        shuf = rng.permutation(labels)
        ma = fates[shuf == group_a].mean(axis=0)
        mb = fates[shuf == group_b].mean(axis=0)
        perm_l1.append(float(np.sum(np.abs(ma - mb))))
    perm_l1 = np.array(perm_l1)
    perm_p = float((np.sum(perm_l1 >= obs_l1) + 1) / (n_perm + 1))

    # Bootstrap CI on L1 shift per fate
    ma_cells = ad[ad.obs[group_col].astype(str) == group_a]
    mb_cells = ad[ad.obs[group_col].astype(str) == group_b]
    boot_deltas = []
    fa = ma_cells.obs[fate_cols].astype(float).to_numpy()
    fb = mb_cells.obs[fate_cols].astype(float).to_numpy()
    for _ in range(n_boot):
        ia = rng.integers(0, fa.shape[0], fa.shape[0])
        ib = rng.integers(0, fb.shape[0], fb.shape[0])
        boot_deltas.append(fa[ia].mean(axis=0) - fb[ib].mean(axis=0))
    boot_deltas = np.array(boot_deltas)
    ci_low = np.percentile(boot_deltas, 2.5, axis=0)
    ci_high = np.percentile(boot_deltas, 97.5, axis=0)

    fate_rows = []
    for i, fc in enumerate(fate_cols):
        fate_rows.append(
            {
                "fate": fc,
                "mean_a": float(means[group_a][i]),
                "mean_b": float(means[group_b][i]),
                "delta_a_minus_b": float(obs_delta[i]),
                "boot_ci95_low": float(ci_low[i]),
                "boot_ci95_high": float(ci_high[i]),
            }
        )

    return {
        "path": str(h5ad_path),
        "group_col": group_col,
        "group_a": group_a,
        "group_b": group_b,
        "n_cells": int(ad.n_obs),
        "n_perm": n_perm,
        "obs_l1_shift": obs_l1,
        "perm_p_l1_shift": perm_p,
        "fate_details": fate_rows,
        "interpretation": "Permutation p tests whether age-group fate profiles differ beyond label shuffling",
    }


def run_all(out_dir: Path | None = None) -> dict[str, Any]:
    out_dir = out_dir or CR_DIR
    report: dict[str, Any] = {"tests": []}
    for ct in ("endothelial", "opc"):
        h5 = out_dir / f"{ct}_cellrank.h5ad"
        if not h5.exists():
            report["tests"].append({"cell_type": ct, "error": f"missing {h5}"})
            continue
        res = fate_shift_permutation(h5)
        res["cell_type"] = ct
        report["tests"].append(res)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fate_permutation_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    rows = []
    for t in report["tests"]:
        if "fate_details" in t:
            for fd in t["fate_details"]:
                rows.append({"cell_type": t["cell_type"], **fd, "perm_p_l1": t.get("perm_p_l1_shift")})
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "fate_permutation_details.csv", index=False)
    return report
