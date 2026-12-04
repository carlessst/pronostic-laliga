from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from ..markets import score_grid
from .base import Forecast, history


class PoissonModel:
    """Poisson amb atac/defensa per equip, localia i ponderació temporal.

    log λ_local = μ + localia + atac_local + defensa_visitant
    log λ_visit = μ + atac_visitant + defensa_local
    Regularització L2 suau (equival a un prior centrat en l'equip mitjà).
    """

    name = "poisson"
    use_rho = False

    def __init__(self, half_life_days: float = 365, window_days: int = 4 * 365, ridge: float = 2.0):
        self.half_life_days, self.window_days, self.ridge = half_life_days, window_days, ridge
        self.mu, self.home_adv, self.rho = 0.1, 0.25, 0.0
        self.attack: dict[str, float] = {}
        self.defense: dict[str, float] = {}
        self.n_matches: dict[str, int] = {}

    def fit(self, matches: pd.DataFrame, as_of: pd.Timestamp) -> None:
        h = history(matches, as_of, self.window_days)
        if len(h) < 30:
            return
        teams = sorted(set(h.home) | set(h.away))
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        hi, ai = h.home.map(idx).to_numpy(), h.away.map(idx).to_numpy()
        hg, ag = h.home_goals.to_numpy(float), h.away_goals.to_numpy(float)
        age = (as_of - h.kickoff_utc).dt.total_seconds().to_numpy() / 86400
        w = np.exp(-np.log(2) * age / self.half_life_days)
        w = w / w.mean()

        def unpack(x):
            return x[0], x[1], x[2:2 + n], x[2 + n:]

        def f(x):
            mu, ha, att, de = unpack(x)
            lh = mu + ha + att[hi] + de[ai]
            la = mu + att[ai] + de[hi]
            eh, ea = np.exp(lh), np.exp(la)
            ll = (w * (hg * lh - eh + ag * la - ea)).sum()
            pen = self.ridge * ((att ** 2).sum() + (de ** 2).sum())
            rh, ra = w * (hg - eh), w * (ag - ea)
            g = np.zeros_like(x)
            g[0] = rh.sum() + ra.sum()
            g[1] = rh.sum()
            g[2:2 + n] = np.bincount(hi, rh, n) + np.bincount(ai, ra, n) - 2 * self.ridge * att
            g[2 + n:] = np.bincount(ai, rh, n) + np.bincount(hi, ra, n) - 2 * self.ridge * de
            return -(ll - pen), -g

        x0 = np.zeros(2 + 2 * n); x0[0], x0[1] = 0.1, 0.25
        res = minimize(f, x0, jac=True, method="L-BFGS-B")
        mu, ha, att, de = unpack(res.x)
        self.mu, self.home_adv = float(mu), float(ha)
        self.attack = dict(zip(teams, map(float, att)))
        self.defense = dict(zip(teams, map(float, de)))
        counts = pd.concat([h.home, h.away]).value_counts()
        self.n_matches = {t: int(counts.get(t, 0)) for t in teams}
        if self.use_rho:
            lh = np.exp(mu + ha + att[hi] + de[ai]); la = np.exp(mu + att[ai] + de[hi])
            hgi, agi = hg.astype(int), ag.astype(int)

            low = (hgi <= 1) & (agi <= 1)
            lh_l, la_l, hg_l, ag_l, w_l = lh[low], la[low], hgi[low], agi[low], w[low]

            def nll_rho_fast(r):
                t = np.where((hg_l == 0) & (ag_l == 0), 1 - lh_l * la_l * r,
                     np.where((hg_l == 0) & (ag_l == 1), 1 + lh_l * r,
                     np.where((hg_l == 1) & (ag_l == 0), 1 + la_l * r, 1 - r)))
                return -(w_l * np.log(np.clip(t, 1e-10, None))).sum()

            self.rho = float(minimize_scalar(nll_rho_fast, bounds=(-0.3, 0.3), method="bounded").x)

    def team_params(self, team: str) -> tuple[float, float]:
        if team in self.attack:
            return self.attack[team], self.defense[team]
        if len(self.attack) < 3:
            return -0.2, 0.2
        strength = sorted(self.attack, key=lambda t: self.attack[t] - self.defense[t])[:3]
        return (float(np.mean([self.attack[t] for t in strength])),
                float(np.mean([self.defense[t] for t in strength])))

    def lambdas(self, home: str, away: str) -> tuple[float, float]:
        ah, dh = self.team_params(home)
        aa, da = self.team_params(away)
        return float(np.exp(self.mu + self.home_adv + ah + da)), float(np.exp(self.mu + aa + dh))

    def predict(self, home: str, away: str) -> Forecast:
        lh, la = self.lambdas(home, away)
        g = score_grid(lh, la, self.rho)
        i, j = np.indices(g.shape)
        return Forecast(float(g[i > j].sum()), float(g[i == j].sum()), float(g[i < j].sum()), lh, la, g)
