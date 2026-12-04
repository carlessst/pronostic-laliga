"""Matriu de marcadors i mercats derivats."""
from __future__ import annotations

import numpy as np
from scipy.stats import poisson

LINES = ("0.5", "1.5", "2.5", "3.5", "4.5")


def _tau(i: np.ndarray, j: np.ndarray, lh: float, la: float, rho: float) -> np.ndarray:
    t = np.ones_like(i, dtype=float)
    t[(i == 0) & (j == 0)] = 1 - lh * la * rho
    t[(i == 0) & (j == 1)] = 1 + lh * rho
    t[(i == 1) & (j == 0)] = 1 + la * rho
    t[(i == 1) & (j == 1)] = 1 - rho
    return np.clip(t, 1e-10, None)


def score_grid(lam_h: float, lam_a: float, rho: float = 0.0, max_goals: int = 10) -> np.ndarray:
    """P(gols local = i, gols visitant = j), i, j ∈ 0..max_goals, normalitzada a 1."""

    k = np.arange(max_goals + 1)
    i, j = np.meshgrid(k, k, indexing="ij")
    g = np.outer(poisson.pmf(k, lam_h), poisson.pmf(k, lam_a)) * _tau(i, j, lam_h, lam_a, rho)
    return g / g.sum()


def derive_markets(grid: np.ndarray, lam_h: float | None = None, lam_a: float | None = None) -> dict:
    n = grid.shape[0]
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    p_home, p_draw, p_away = grid[i > j].sum(), grid[i == j].sum(), grid[i < j].sum()
    tot = i + j
    m: dict = {
        "p_home": float(p_home), "p_draw": float(p_draw), "p_away": float(p_away),
        "p_1x": float(p_home + p_draw), "p_x2": float(p_draw + p_away), "p_12": float(p_home + p_away),
        "btts": float(grid[1:, 1:].sum()),
        "home_clean_sheet": float(grid[:, 0].sum()), "away_clean_sheet": float(grid[0, :].sum()),
        "exp_home": float((i * grid).sum()), "exp_away": float((j * grid).sum()),
    }
    for line in LINES:
        over = float(grid[tot > float(line)].sum())
        m[f"over_{line}"], m[f"under_{line}"] = over, 1.0 - over
    order = np.argsort(grid, axis=None)[::-1][:5]
    m["top_scores"] = [{"score": f"{a}-{b}", "p": float(grid[a, b])}
                       for a, b in zip(*np.unravel_index(order, grid.shape))]
    if lam_h is not None and lam_a is not None:
        m["tail_mass"] = float(1 - poisson.cdf(n - 1, lam_h) * poisson.cdf(n - 1, lam_a))
    else:
        m["tail_mass"] = float(1 - poisson.cdf(n - 1, m["exp_home"]) * poisson.cdf(n - 1, m["exp_away"]))
    return m
