from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd


@dataclass
class Forecast:
    p_home: float
    p_draw: float
    p_away: float
    lam_home: float | None = None
    lam_away: float | None = None
    grid: np.ndarray | None = None


class Model(Protocol):
    name: str

    def fit(self, matches: pd.DataFrame, as_of: pd.Timestamp) -> None: ...

    def predict(self, home: str, away: str) -> Forecast: ...


def history(matches: pd.DataFrame, as_of: pd.Timestamp, window_days: int | None = None) -> pd.DataFrame:
    """Només partits jugats abans de `as_of` (anti-leakage)."""
    ko = pd.to_datetime(matches["kickoff_utc"], utc=True)
    mask = (ko < as_of) & (matches["status"] == "played")
    if window_days is not None:
        mask &= ko >= as_of - pd.Timedelta(days=window_days)
    out = matches.loc[mask].copy()
    out["kickoff_utc"] = ko[mask]
    out["home_goals"] = out["home_goals"].astype(int)
    out["away_goals"] = out["away_goals"].astype(int)
    return out.sort_values("kickoff_utc")


def outcome(hg, ag) -> np.ndarray:
    """0 local, 1 empat, 2 visitant."""
    hg, ag = np.asarray(hg), np.asarray(ag)
    return np.where(hg > ag, 0, np.where(hg == ag, 1, 2))
