from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Forecast, history, outcome


class FrequencyModel:
    """Freqüències 1X2 de LaLiga en les últimes 3 temporades (inclou l'efecte localia)."""

    name = "frequencies"

    def __init__(self, window_days: int = 3 * 365):
        self.window_days = window_days
        self.p = np.array([0.45, 0.27, 0.28])

    def fit(self, matches: pd.DataFrame, as_of: pd.Timestamp) -> None:
        h = history(matches, as_of, self.window_days)
        if len(h):
            counts = np.bincount(outcome(h.home_goals, h.away_goals), minlength=3) + 1.0
            self.p = counts / counts.sum()

    def predict(self, home: str, away: str) -> Forecast:
        return Forecast(*map(float, self.p))
