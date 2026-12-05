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


def adjust_grid(grid: np.ndarray, draw_boost: float = 0.0, target_1x2: tuple[float, float, float] | None = None) -> np.ndarray:
    """Corregeix una graella de marcadors i manté la coherència entre mercats.

    1. draw_boost: multiplica els marcadors d'empat per (1 + draw_boost) i renormalitza.
    2. target_1x2: escala les tres zones (victòria local, empat, victòria visitant) perquè sumin exactament
       aquestes probabilitats (p. ex. la barreja amb l'Elo). La forma dels marcadors dins de cada zona no canvia,
       i tots els altres mercats (gols, ambdós marquen...) surten de la graella resultant."""
    g = np.asarray(grid, dtype=float).copy()
    n = g.shape[0]
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    zones = (i > j, i == j, i < j)
    if draw_boost:
        g[zones[1]] *= 1 + draw_boost
        g /= g.sum()
    if target_1x2 is not None:
        for z, p in zip(zones, target_1x2):
            s = g[z].sum()
            if s > 0:
                g[z] *= p / s
        g /= g.sum()
    return g


def combine_1x2(p_dc: np.ndarray, p_elo: np.ndarray | None, draw_boost: float, elo_weight: float) -> np.ndarray:
    """El mateix que adjust_grid però directament sobre probabilitats 1X2 (n × 3): és exacte, perquè l'ajust
    dels empats i la barreja només depenen dels totals de cada zona."""
    p = np.asarray(p_dc, dtype=float).copy()
    p[:, 1] *= 1 + draw_boost
    p /= p.sum(axis=1, keepdims=True)
    if p_elo is not None and elo_weight < 1:
        p = elo_weight * p + (1 - elo_weight) * np.asarray(p_elo, dtype=float)
    return p
