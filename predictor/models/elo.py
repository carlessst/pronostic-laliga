from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from .base import Forecast, history, outcome


def _gd_mult(gd: int) -> float:
    gd = abs(gd)
    return 1.0 if gd <= 1 else 1.5 if gd == 2 else (11 + gd) / 8


class EloModel:
    """Elo amb avantatge de local i multiplicador per diferència de gols.

    Les probabilitats 1X2 surten d'una logística ordinal ajustada sobre
    la diferència de rating prepartit (Rh + H - Ra) dels últims partits.
    """

    name = "elo"

    def __init__(self, k: float = 12, home_adv: float = 60, init: float = 1500,
                 fit_window_days: int = 5 * 365, regress: float = 0.0):
        self.k, self.home_adv, self.init, self.fit_window_days = k, home_adv, init, fit_window_days
        self.regress = regress  # a cada estiu, els ratings tornen aquesta fracció cap a la mitjana
        self.ratings: dict[str, float] = {}
        self.history_ratings: list[tuple[pd.Timestamp, str, float]] = []
        self.coef = np.array([0.004, -0.35, 0.75])  # b, c1, c2 per defecte

    def _promoted(self) -> float:
        if len(self.ratings) < 3:
            return self.init - 100
        return float(np.mean(sorted(self.ratings.values())[:3]))

    def _rating(self, team: str) -> float:
        return self.ratings.get(team, self._promoted())

    def fit(self, matches: pd.DataFrame, as_of: pd.Timestamp) -> None:
        h = history(matches, as_of)
        self.ratings, self.history_ratings = {}, []
        diffs, ys, times = [], [], []
        last_season = None
        cols = ["kickoff_utc", "home", "away", "home_goals", "away_goals"] + (["season"] if "season" in h else [])
        for row in h[cols].itertuples(index=False):
            ko, home, away, hg, ag = row[:5]
            if self.regress and len(row) > 5 and row[5] != last_season:
                if last_season is not None and self.ratings:
                    mean = float(np.mean(list(self.ratings.values())))
                    self.ratings = {t: r + self.regress * (mean - r) for t, r in self.ratings.items()}
                last_season = row[5]
            rh, ra = self._rating(home), self._rating(away)
            d = rh + self.home_adv - ra
            e = 1 / (1 + 10 ** (-d / 400))
            s = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
            delta = self.k * _gd_mult(hg - ag) * (s - e)
            self.ratings[home], self.ratings[away] = rh + delta, ra - delta
            self.history_ratings += [(ko, home, rh + delta), (ko, away, ra - delta)]
            diffs.append(d); ys.append(outcome(hg, ag)); times.append(ko)
        if len(diffs) >= 100:
            t = pd.to_datetime(pd.Series(times), utc=True)
            keep = (t >= as_of - pd.Timedelta(days=self.fit_window_days)).to_numpy()
            self._fit_ordinal(np.array(diffs)[keep], np.array(ys)[keep])

    def _fit_ordinal(self, d: np.ndarray, y: np.ndarray) -> None:
        def nll(theta):
            p = self._probs(d, theta)
            return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).sum()

        res = minimize(nll, self.coef, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 4000})
        if res.success or res.fun < nll(self.coef):
            self.coef = res.x

    @staticmethod
    def _probs(d: np.ndarray, theta) -> np.ndarray:
        b, c1, c2 = theta
        p_away = expit(c1 - b * d)
        p_not_home = expit(max(c2, c1 + 1e-6) - b * d)
        p = np.stack([1 - p_not_home, p_not_home - p_away, p_away], axis=-1)
        p = np.clip(p, 1e-9, None)
        return p / p.sum(axis=-1, keepdims=True)

    def predict(self, home: str, away: str) -> Forecast:
        d = self._rating(home) + self.home_adv - self._rating(away)
        p = self._probs(np.array([d]), self.coef)[0]
        return Forecast(*map(float, p))
