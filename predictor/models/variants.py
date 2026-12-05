"""Variants de Dixon–Coles per provar sobre l'històric (només entren al model oficial si milloren la validació).

- TeamHomeDC: cada equip té el seu propi avantatge de jugar a casa, contret cap a la mitjana de la lliga.
- NegBinDC: els gols segueixen una binomial negativa (més dispersa que la Poisson) en lloc d'una Poisson.
- DrawDC: corregeix la probabilitat d'empat amb un factor (els models de Poisson solen quedar-se curts d'empats).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import nbinom, poisson

from ..markets import _tau
from .base import Forecast, history
from .dixon_coles import DixonColesModel


def _forecast(g: np.ndarray, lh: float, la: float) -> Forecast:
    g = g / g.sum()
    i, j = np.indices(g.shape)
    return Forecast(float(g[i > j].sum()), float(g[i == j].sum()), float(g[i < j].sum()), lh, la, g)


class TeamHomeDC(DixonColesModel):
    """λ_local · e^{δ_i}, λ_visitant · e^{−δ_i}: δ_i és l'avantatge de casa propi de l'equip i (més enllà del de la
    lliga). Una regularització (beta_ridge, en «partits ponderats») empeny δ_i cap a 0: un equip només té una localia
    diferent de la mitjana si les dades ho demostren de manera clara."""

    name = "dixon-coles+casa"

    def __init__(self, beta_ridge: float = 30.0, symmetric: bool = True, **kw):
        super().__init__(**kw)
        self.beta_ridge, self.symmetric = beta_ridge, symmetric
        self.delta: dict[str, float] = {}
        self._teams: list[str] = []

    def _context_matrix(self, h: pd.DataFrame):
        self._teams = sorted(set(h.home) | set(h.away))
        idx = {t: k for k, t in enumerate(self._teams)}
        Xh = np.zeros((len(h), len(self._teams)))
        Xh[np.arange(len(h)), [idx[t] for t in h.home]] = 1.0
        Xa = -Xh if self.symmetric else np.zeros_like(Xh)
        return Xh, Xa

    def _set_context_beta(self, b) -> None:
        self.delta = dict(zip(self._teams, map(float, b))) if len(b) else {}

    def predict(self, home: str, away: str) -> Forecast:
        lh, la = self.lambdas(home, away)
        d = self.delta.get(home, 0.0)
        lh, la = lh * np.exp(d), la * (np.exp(-d) if self.symmetric else 1.0)
        k = np.arange(11)
        i, j = np.meshgrid(k, k, indexing="ij")
        g = np.outer(poisson.pmf(k, lh), poisson.pmf(k, la)) * _tau(i, j, lh, la, self.rho)
        return _forecast(g, lh, la)


class NegBinDC(DixonColesModel):
    """Igual que Dixon–Coles, però amb gols binomials negatius: Var = λ + λ²/r. El paràmetre r s'estima amb
    l'historial ponderat (si els gols no són més dispersos que una Poisson, r surt molt gran i és el mateix model)."""

    name = "dixon-coles+nb"

    def __init__(self, **kw):
        super().__init__(**kw)
        self.r = 1e6

    def fit(self, matches: pd.DataFrame, as_of: pd.Timestamp) -> None:
        super().fit(matches, as_of)
        h = history(matches, as_of)
        h = h[h.kickoff_utc >= pd.Timestamp(as_of) - pd.Timedelta(days=self.window_days)]
        age = (pd.Timestamp(as_of) - h.kickoff_utc).dt.days.to_numpy()
        w = 0.5 ** (age / self.half_life_days)
        lam = np.array([self.lambdas(a, b) for a, b in zip(h.home, h.away)])
        y = np.c_[h.home_goals.to_numpy(float), h.away_goals.to_numpy(float)]

        def nll(log_r):
            r = np.exp(log_r)
            p = r / (r + lam)
            return -(w[:, None] * nbinom.logpmf(y, r, p)).sum()

        self.r = float(np.exp(minimize_scalar(nll, bounds=(0.0, 12.0), method="bounded").x))

    def predict(self, home: str, away: str) -> Forecast:
        lh, la = self.lambdas(home, away)
        k = np.arange(11)
        i, j = np.meshgrid(k, k, indexing="ij")
        ph = nbinom.pmf(k, self.r, self.r / (self.r + lh))
        pa = nbinom.pmf(k, self.r, self.r / (self.r + la))
        g = np.outer(ph, pa) * _tau(i, j, lh, la, self.rho)
        return _forecast(g, lh, la)


class DrawDC(DixonColesModel):
    """Multiplica els marcadors d'empat per (1 + boost) i renormalitza."""

    name = "dixon-coles+empat"

    def __init__(self, boost: float = 0.05, **kw):
        super().__init__(**kw)
        self.boost = boost

    def predict(self, home: str, away: str) -> Forecast:
        f = super().predict(home, away)
        g = f.grid.copy()
        g[np.diag_indices_from(g)] *= 1 + self.boost
        return _forecast(g, f.lam_home, f.lam_away)


class CovariateDC(DixonColesModel):
    """Dixon–Coles + covariables de partit: per a cada una, la diferència (local − visitant) de la mitjana recent
    dels dos equips. λ_local · e^{β·x}, λ_visitant · e^{−β·x}; β s'estima alhora que la força dels equips i una
    regularització l'empeny cap a 0 (si la covariable no aporta res més que la força, β ≈ 0)."""

    name = "dixon-coles+cov"
    uses_fixture = True

    def __init__(self, features: pd.DataFrame, cols: list[str], beta_ridge: float = 20.0, **kw):
        super().__init__(**kw)
        self.features, self.cols, self.beta_ridge = features, list(cols), beta_ridge
        self.beta = np.zeros(len(self.cols))

    def _xrow(self, fid):
        if fid is None or fid not in self.features.index:
            return np.zeros(len(self.cols))
        return np.nan_to_num(self.features.loc[fid, self.cols].to_numpy(float))

    def _context_matrix(self, h: pd.DataFrame):
        X = np.array([self._xrow(f) for f in h.fixture_id]) if len(h) else np.zeros((0, len(self.cols)))
        return X, -X

    def _set_context_beta(self, b) -> None:
        self.beta = np.asarray(b, dtype=float) if len(b) else np.zeros(len(self.cols))

    def predict(self, home: str, away: str, fixture_id: str | None = None) -> Forecast:
        lh, la = self.lambdas(home, away)
        x = self._xrow(fixture_id) @ self.beta
        lh, la = lh * np.exp(x), la * np.exp(-x)
        k = np.arange(11)
        i, j = np.meshgrid(k, k, indexing="ij")
        g = np.outer(poisson.pmf(k, lh), poisson.pmf(k, la)) * _tau(i, j, lh, la, self.rho)
        return _forecast(g, lh, la)


def rolling_diff_features(long: pd.DataFrame, cols: list[str], n: int = 10) -> pd.DataFrame:
    """long: una fila per equip i partit (fixture_id, kickoff, team, venue i les columnes). Per a cada partit,
    mitjana de cada columna en els `n` partits ANTERIORS de cada equip (cap dada del mateix partit ni del futur),
    estandarditzada, i diferència local − visitant."""
    d = long.sort_values("kickoff").copy()
    for c in cols:
        d[c + "_r"] = d.groupby("team")[c].transform(lambda s: s.shift(1).rolling(n, min_periods=3).mean())
        mu, sd = d[c + "_r"].mean(), d[c + "_r"].std() or 1.0
        d[c + "_r"] = (d[c + "_r"] - mu) / sd
    h = d[d.venue == "home"].set_index("fixture_id")[[c + "_r" for c in cols]]
    a = d[d.venue == "away"].set_index("fixture_id")[[c + "_r" for c in cols]]
    out = (h - a.reindex(h.index)).fillna(0.0)
    out.columns = cols
    return out
