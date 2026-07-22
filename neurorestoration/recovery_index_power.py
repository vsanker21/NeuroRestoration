"""Sample-size power for Recovery Index vs functional recovery (Spearman correlation)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def fisher_z_sample_size(
    rho: float,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
) -> int:
    """
    Approximate n pairs for Spearman/Pearson correlation (Fisher z transform).

    Uses formula: n = ((z_{alpha/2} + z_{beta}) / (0.5 * ln((1+r)/(1-r))))^2 + 3
    """
    rho = max(min(float(rho), 0.999), -0.999)
    if two_sided:
        z_alpha = stats.norm.ppf(1 - alpha / 2)
    else:
        z_alpha = stats.norm.ppf(1 - alpha)
    z_beta = stats.norm.ppf(power)
    z_r = 0.5 * math.log((1 + rho) / (1 - rho))
    if z_r == 0:
        return 9999
    n = ((z_alpha + z_beta) / z_r) ** 2 + 3
    return int(math.ceil(n))


def power_at_n(
    n: int,
    rho: float,
    alpha: float = 0.05,
    two_sided: bool = True,
) -> float:
    """Achieved power given n and target correlation (approximate)."""
    rho = max(min(float(rho), 0.999), -0.999)
    if two_sided:
        z_crit = stats.norm.ppf(1 - alpha / 2)
    else:
        z_crit = stats.norm.ppf(1 - alpha)
    z_r = 0.5 * math.log((1 + rho) / (1 - rho))
    se = 1 / math.sqrt(n - 3)
    z_obs = z_r / se
    if two_sided:
        p = 2 * (1 - stats.norm.cdf(abs(z_obs)))
    else:
        p = 1 - stats.norm.cdf(z_obs)
    # Power = P(reject | rho) — approximate via non-central z
    from scipy.stats import norm

    ncp = z_r / se
    if two_sided:
        return float(1 - norm.cdf(z_crit - ncp) + norm.cdf(-z_crit - ncp))
    return float(1 - norm.cdf(z_crit - ncp))


def build_power_table(
    effect_sizes: list[float] | None = None,
    alpha: float = 0.05,
    target_power: float = 0.8,
    n_grid: list[int] | None = None,
) -> pd.DataFrame:
    effect_sizes = effect_sizes or [0.4, 0.5, 0.6, 0.7, 0.8]
    rows: list[dict[str, Any]] = []
    for rho in effect_sizes:
        n_req = fisher_z_sample_size(rho, alpha=alpha, power=target_power, two_sided=True)
        rows.append(
            {
                "target_spearman_rho": rho,
                "alpha": alpha,
                "target_power": target_power,
                "n_animals_required_approx": n_req,
                "recommend_n_with_15pct_dropout": int(math.ceil(n_req * 1.15)),
            }
        )
    if n_grid:
        for n in n_grid:
            for rho in effect_sizes:
                rows.append(
                    {
                        "n_animals": n,
                        "target_spearman_rho": rho,
                        "achieved_power_approx": round(power_at_n(n, rho, alpha=alpha), 3),
                    }
                )
    return pd.DataFrame(rows)


def monte_carlo_power(
    n_animals: int,
    rho: float,
    n_sim: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Simulation-based power for Spearman (robust for small n)."""
    rng = np.random.default_rng(seed)
    rejects = 0
    for _ in range(n_sim):
        cov = [[1, rho], [rho, 1]]
        xy = rng.multivariate_normal([0, 0], cov, size=n_animals)
        r, p = stats.spearmanr(xy[:, 0], xy[:, 1])
        if p < alpha and r > 0:
            rejects += 1
    return {"n_animals": n_animals, "rho": rho, "power_spearman_mc": rejects / n_sim, "n_sim": n_sim}


def monte_carlo_power_with_dropout(
    n_enrolled: int,
    rho: float,
    dropout_fraction: float,
    n_sim: int = 3000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """
    Power when a fraction of animals lack complete behavior + scRNA (excluded from analysis).
    """
    rng = np.random.default_rng(seed)
    rejects = 0
    for _ in range(n_sim):
        mask = rng.random(n_enrolled) > dropout_fraction
        n_complete = int(mask.sum())
        if n_complete < 8:
            continue
        cov = [[1, rho], [rho, 1]]
        xy = rng.multivariate_normal([0, 0], cov, size=n_complete)
        r, p = stats.spearmanr(xy[:, 0], xy[:, 1])
        if p < alpha and r > 0:
            rejects += 1
    return {
        "n_enrolled": n_enrolled,
        "dropout_fraction": dropout_fraction,
        "rho": rho,
        "power_spearman_mc": rejects / n_sim,
        "n_sim": n_sim,
        "note": "Animals dropped entirely if incomplete; analysis requires n>=8 complete pairs",
    }


def build_dropout_power_table(
    n_enrolled_grid: list[int] | None = None,
    dropout_fractions: list[float] | None = None,
    rhos: list[float] | None = None,
    n_sim: int = 2000,
) -> pd.DataFrame:
    n_enrolled_grid = n_enrolled_grid or [16, 18, 20, 22, 24]
    dropout_fractions = dropout_fractions or [0.0, 0.10, 0.15, 0.20, 0.25]
    rhos = rhos or [0.5, 0.6, 0.7]
    rows = []
    for n in n_enrolled_grid:
        for d in dropout_fractions:
            for rho in rhos:
                rows.append(monte_carlo_power_with_dropout(n, rho, d, n_sim=n_sim))
    return pd.DataFrame(rows)
