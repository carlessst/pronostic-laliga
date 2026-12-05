"""Dixon–Coles + efectes de context (baixes i calendari) estimats sobre l'històric."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..markets import score_grid
from .base import Forecast
from .dixon_coles import DixonColesModel

EFFECTS = ["own_att_abs", "opp_def_abs", "own_short", "opp_short", "own_load", "opp_load"]
GROUPS = {"abs": [0, 1], "cal": [2, 3, 4, 5]}


class AdjustedDCModel(DixonColesModel):
    """λ' = λ · exp(β·x): x són les baixes i el cansament propis i del rival.

    Els coeficients β s'estimen alhora que l'atac i la defensa de cada equip: així la força d'un equip
    és la que té amb tots els jugadors i les baixes s'expliquen a part (si s'estimessin després, la
    força de l'equip ja s'hauria «menjat» l'efecte de les baixes). Una regularització empeny β cap a 0."""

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

    def _context_matrix(self, h: pd.DataFrame):
        if not len(self.features) or not self.mask.any():
            return None, None
        cols = np.flatnonzero(self.mask)
        X = [self._x(f) for f in h.fixture_id]
        return np.array([x[0] for x in X])[:, cols], np.array([x[1] for x in X])[:, cols]

    def _set_context_beta(self, b) -> None:
        self.beta = np.zeros(len(EFFECTS))
        if len(b):
            self.beta[np.flatnonzero(self.mask)] = b

    def predict(self, home: str, away: str, fixture_id: str | None = None) -> Forecast:
        lh, la = self.lambdas(home, away)
        xh, xa = self._x(fixture_id)
        lh, la = lh * float(np.exp(xh @ self.beta)), la * float(np.exp(xa @ self.beta))
        g = score_grid(lh, la, self.rho)
        i, j = np.indices(g.shape)
        return Forecast(float(g[i > j].sum()), float(g[i == j].sum()), float(g[i < j].sum()), lh, la, g)
