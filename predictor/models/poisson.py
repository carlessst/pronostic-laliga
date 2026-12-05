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
    Regularització L2 cap a un valor previ: l'equip mitjà (0) per als equips establerts i
    la força típica d'un ascendit per als que tenen menys de `new_team_matches` partits a la
    finestra. `ridge` equival aproximadament al nombre de partits que «val» el prior.
    """

    name = "poisson"
    use_rho = False

    def __init__(self, half_life_days: float = 365, window_days: int = 4 * 365, ridge: float = 2.0,
                 newcomer_ridge: float = 40.0, new_team_matches: int = 60, xg_weight: float = 0.0,
                 shot_weight: float = 0.0, xg_fill: bool = True):
        self.half_life_days, self.window_days, self.ridge = half_life_days, window_days, ridge
        self.newcomer_ridge, self.new_team_matches = newcomer_ridge, new_team_matches
        self.xg_weight = xg_weight
        self.shot_weight = shot_weight  # pes de l'«xG aproximat» a partir dels xuts (xuts a porteria i fora)
        self.xg_fill = xg_fill  # si falta l'xG d'un partit, fer servir l'xG aproximat
        self.promoted_prior = (-0.2, 0.2)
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
        goals_h, goals_a = hg.copy(), ag.copy()
        proxy_h = proxy_a = None
        if (self.shot_weight > 0 or self.xg_fill) and "home_sot" in h and "home_shots" in h:
            # xG aproximat: gols ≈ a·(xuts a porteria) + b·(xuts fora), ajustat amb l'historial disponible
            sh = np.r_[h.home_shots.to_numpy(float), h.away_shots.to_numpy(float)]
            st = np.r_[h.home_sot.to_numpy(float), h.away_sot.to_numpy(float)]
            gl = np.r_[goals_h, goals_a]
            ok = np.isfinite(sh) & np.isfinite(st)
            if ok.sum() > 100:
                X = np.c_[st[ok], np.clip(sh[ok] - st[ok], 0, None)]
                coef, *_ = np.linalg.lstsq(X, gl[ok], rcond=None)
                def prox(s_, t_):
                    return np.where(np.isfinite(s_) & np.isfinite(t_), coef[0] * t_ + coef[1] * np.clip(s_ - t_, 0, None), np.nan)
                proxy_h = prox(h.home_shots.to_numpy(float), h.home_sot.to_numpy(float))
                proxy_a = prox(h.away_shots.to_numpy(float), h.away_sot.to_numpy(float))
        if self.xg_weight > 0 and "home_xg" in h and "away_xg" in h:
            # objectiu = barreja de gols reals i xG (quan n'hi ha); la versemblança de Poisson admet valors no enters
            hx, ax = h.home_xg.to_numpy(float), h.away_xg.to_numpy(float)
            if self.xg_fill and proxy_h is not None:
                hx = np.where(np.isfinite(hx), hx, proxy_h)
                ax = np.where(np.isfinite(ax), ax, proxy_a)
            w = self.xg_weight
            hg = np.where(np.isfinite(hx), (1 - w) * hg + w * hx, hg)
            ag = np.where(np.isfinite(ax), (1 - w) * ag + w * ax, ag)
        if self.shot_weight > 0 and proxy_h is not None:
            v = self.shot_weight
            hg = np.where(np.isfinite(proxy_h), (1 - v) * hg + v * proxy_h, hg)
            ag = np.where(np.isfinite(proxy_a), (1 - v) * ag + v * proxy_a, ag)
        age = (as_of - h.kickoff_utc).dt.total_seconds().to_numpy() / 86400
        w = np.exp(-np.log(2) * age / self.half_life_days)
        w = w / w.mean()

        Xh, Xa = self._context_matrix(h)  # variables de context (None si no n'hi ha): s'estimen alhora
        nb = 0 if Xh is None else Xh.shape[1]
        if nb == 0:
            Xh = Xa = np.zeros((len(h), 0))
        kb = float(getattr(self, "beta_ridge", 0.0))

        def unpack(x):
            return x[0], x[1], x[2:2 + n], x[2 + n:2 + 2 * n]

        counts = pd.concat([h.home, h.away]).value_counts()
        n_team = np.array([int(counts.get(t, 0)) for t in teams])
        threshold = min(self.new_team_matches, 0.5 * n_team.max())
        new = n_team < threshold
        pa, pdf = np.zeros(n), np.zeros(n)
        k = np.full(n, float(self.ridge))

        def f(x):
            mu, ha, att, de = unpack(x)
            b = x[2 + 2 * n:]
            lh = mu + ha + att[hi] + de[ai] + Xh @ b
            la = mu + att[ai] + de[hi] + Xa @ b
            eh, ea = np.exp(lh), np.exp(la)
            ll = (w * (hg * lh - eh + ag * la - ea)).sum()
            pen = (k * ((att - pa) ** 2 + (de - pdf) ** 2)).sum() + kb * (b ** 2).sum()
            rh, ra = w * (hg - eh), w * (ag - ea)
            g = np.zeros_like(x)
            g[0] = rh.sum() + ra.sum()
            g[1] = rh.sum()
            g[2:2 + n] = np.bincount(hi, rh, n) + np.bincount(ai, ra, n) - 2 * k * (att - pa)
            g[2 + n:2 + 2 * n] = np.bincount(ai, rh, n) + np.bincount(hi, ra, n) - 2 * k * (de - pdf)
            g[2 + 2 * n:] = Xh.T @ rh + Xa.T @ ra - 2 * kb * b
            return -(ll - pen), -g

        x0 = np.zeros(2 + 2 * n + nb); x0[0], x0[1] = 0.1, 0.25
        res = minimize(f, x0, jac=True, method="L-BFGS-B")
        if new.any() and (~new).sum() >= 3:
            # 2a passada: els equips nous s'acosten a la força d'un equip de la part baixa
            _, _, att0, de0 = unpack(res.x)
            est = np.where(~new)[0]
            weakest = est[np.argsort((att0 - de0)[est])[:3]]
            self.promoted_prior = (float(att0[weakest].mean()), float(de0[weakest].mean()))
            pa[new], pdf[new] = self.promoted_prior
            # la força del prior s'esvaeix a mesura que l'equip juga (sense salts al llindar)
            k[new] = self.ridge + self.newcomer_ridge * (1 - n_team[new] / threshold)
            res = minimize(f, res.x, jac=True, method="L-BFGS-B")
        mu, ha, att, de = unpack(res.x)
        self._set_context_beta(res.x[2 + 2 * n:])
        self.mu, self.home_adv = float(mu), float(ha)
        self.attack = dict(zip(teams, map(float, att)))
        self.defense = dict(zip(teams, map(float, de)))
        self.n_matches = dict(zip(teams, map(int, n_team)))
        if self.use_rho:
            bb = res.x[2 + 2 * n:]
            lh = np.exp(mu + ha + att[hi] + de[ai] + Xh @ bb); la = np.exp(mu + att[ai] + de[hi] + Xa @ bb)
            hgi, agi = goals_h.astype(int), goals_a.astype(int)

            low = (hgi <= 1) & (agi <= 1)
            lh_l, la_l, hg_l, ag_l, w_l = lh[low], la[low], hgi[low], agi[low], w[low]

            def nll_rho_fast(r):
                t = np.where((hg_l == 0) & (ag_l == 0), 1 - lh_l * la_l * r,
                     np.where((hg_l == 0) & (ag_l == 1), 1 + lh_l * r,
                     np.where((hg_l == 1) & (ag_l == 0), 1 + la_l * r, 1 - r)))
                return -(w_l * np.log(np.clip(t, 1e-10, None))).sum()

            self.rho = float(minimize_scalar(nll_rho_fast, bounds=(-0.3, 0.3), method="bounded").x)

    def _context_matrix(self, h: pd.DataFrame):
        return None, None

    def _set_context_beta(self, b) -> None:
        pass

    def team_params(self, team: str) -> tuple[float, float]:
        if team in self.attack:
            return self.attack[team], self.defense[team]
        if len(self.attack) < 3:
            return self.promoted_prior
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
