"""Dixon–Coles + efectes de context (baixes i calendari) estimats sobre l'històric."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..markets import score_grid
from .base import Forecast, history
from .dixon_coles import DixonColesModel

EFFECTS = ["own_att_abs", "opp_def_abs", "own_short", "opp_short", "own_load", "opp_load"]
GROUPS = {"abs": [0, 1], "cal": [2, 3, 4, 5]}


class AdjustedDCModel(DixonColesModel):
    """λ' = λ · exp(β·x): x són les baixes i el cansament propis i del rival.

    Els coeficients β s'estimen amb els partits de la finestra (amb els λ del model base com a punt
    de partida) i una regularització que els empeny cap a 0: si una variable no aporta res, el seu
    efecte queda a prop de zero."""

    name = "dixon-coles-plus"
    uses_fixture = True

    def __init__(self, features: pd.DataFrame | None = None, beta_ridge: float = 20.0, use: str = "both", **kw):
        super().__init__(**kw)
        self.use = use
        self.mask = np.zeros(len(EFFECTS))
        for g in (("abs", "cal") if use == "both" else (use,)):
            self.mask[GROUPS[g]] = 1.0
        self.features = features if features is not None else pd.DataFrame()
        self.beta_ridge = beta_ridge
        self.beta = np.zeros(len(EFFECTS))

    def _x(self, fid: str | None) -> tuple[np.ndarray, np.ndarray]:
        if fid is None or fid not in self.features.index:
            return np.zeros(len(EFFECTS)), np.zeros(len(EFFECTS))
        r = self.features.loc[fid]
        xh = np.array([r.h_att, r.a_def, r.h_short, r.a_short, r.h_load, r.a_load], dtype=float)
        xa = np.array([r.a_att, r.h_def, r.a_short, r.h_short, r.a_load, r.h_load], dtype=float)
        return np.nan_to_num(xh) * self.mask, np.nan_to_num(xa) * self.mask

    def fit(self, matches: pd.DataFrame, as_of: pd.Timestamp) -> None:
        super().fit(matches, as_of)
        self.beta = np.zeros(len(EFFECTS))
        if not self.attack or not len(self.features):
            return
        h = history(matches, as_of, self.window_days)
        h = h[h.fixture_id.isin(self.features.index)]
        if len(h) < 200:
            return
        lam = np.array([self.lambdas(a, b) for a, b in zip(h.home, h.away)])
        X = [self._x(f) for f in h.fixture_id]
        Xh, Xa = np.array([x[0] for x in X]), np.array([x[1] for x in X])
        hg, ag = h.home_goals.to_numpy(float), h.away_goals.to_numpy(float)
        if self.xg_weight > 0 and "home_xg" in h:
            hx, ax = h.home_xg.to_numpy(float), h.away_xg.to_numpy(float)
            hg = np.where(np.isfinite(hx), (1 - self.xg_weight) * hg + self.xg_weight * hx, hg)
            ag = np.where(np.isfinite(ax), (1 - self.xg_weight) * ag + self.xg_weight * ax, ag)
        age = (as_of - h.kickoff_utc).dt.total_seconds().to_numpy() / 86400
        w = np.exp(-np.log(2) * age / self.half_life_days)
        w = w / w.mean()
        X2 = np.vstack([Xh, Xa]); y = np.concatenate([hg, ag]); base = np.log(np.concatenate([lam[:, 0], lam[:, 1]]))
        ww = np.concatenate([w, w])

        def f(b):
            eta = base + X2 @ b
            mu = np.exp(eta)
            nll = -(ww * (y * eta - mu)).sum() + self.beta_ridge * (b ** 2).sum()
            g = -(X2.T @ (ww * (y - mu))) + 2 * self.beta_ridge * b
            return nll, g

        self.beta = minimize(f, np.zeros(len(EFFECTS)), jac=True, method="L-BFGS-B").x

    def predict(self, home: str, away: str, fixture_id: str | None = None) -> Forecast:
        lh, la = self.lambdas(home, away)
        xh, xa = self._x(fixture_id)
        lh, la = lh * float(np.exp(xh @ self.beta)), la * float(np.exp(xa @ self.beta))
        g = score_grid(lh, la, self.rho)
        i, j = np.indices(g.shape)
        return Forecast(float(g[i > j].sum()), float(g[i == j].sum()), float(g[i < j].sum()), lh, la, g)
