"""Variables de context per partit: baixes i calendari (descans i acumulació de partits)."""
from __future__ import annotations

import numpy as np
import pandas as pd

COLUMNS = ["h_abs", "a_abs", "h_short", "a_short", "h_load", "a_load"]


def schedule_features(matches: pd.DataFrame, other: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per a cada partit de lliga: si l'equip ve d'un descans curt (≤ 4 dies des del partit anterior,
    de qualsevol competició) i quants partits ha jugat els 14 dies anteriors (per sobre de 2)."""
    ko = pd.to_datetime(matches.kickoff_utc, utc=True)
    games = [pd.DataFrame({"team": matches.home, "t": ko}), pd.DataFrame({"team": matches.away, "t": ko})]
    if other is not None and len(other):
        t = pd.to_datetime(other.date, utc=True)
        games += [pd.DataFrame({"team": other.home, "t": t}), pd.DataFrame({"team": other.away, "t": t})]
    allg = pd.concat(games).dropna().drop_duplicates().sort_values("t")
    by_team = {k: g.t.dt.tz_convert(None).to_numpy() for k, g in allg.groupby("team")}
    out = {}
    for fid, h, a, t in zip(matches.fixture_id, matches.home, matches.away, ko.dt.tz_convert(None)):
        row = {}
        for side, team in (("h", h), ("a", a)):
            ts = by_team.get(team, np.array([], dtype="datetime64[ns]"))
            t64 = t.to_datetime64()
            prev = ts[ts < t64]
            rest = (t64 - prev[-1]) / np.timedelta64(1, "D") if len(prev) else 99.0
            n14 = int((prev >= t64 - np.timedelta64(14, "D")).sum())
            row[f"{side}_short"] = 1.0 if rest <= 4.0 else 0.0
            row[f"{side}_load"] = float(max(0, n14 - 2))
            row[f"{side}_rest"] = float(rest)
        out[fid] = row
    return pd.DataFrame.from_dict(out, orient="index")


def build_features(matches: pd.DataFrame, absences: pd.DataFrame | None = None,
                   other: pd.DataFrame | None = None) -> pd.DataFrame:
    f = schedule_features(matches, other)
    f["h_abs"], f["a_abs"] = 0.0, 0.0
    if absences is not None and len(absences):
        piv = absences.pivot_table(index="fixture_id", columns="side", values="absent_imp", aggfunc="first")
        f["h_abs"] = piv.get("home", pd.Series(dtype=float)).reindex(f.index).fillna(0.0)
        f["a_abs"] = piv.get("away", pd.Series(dtype=float)).reindex(f.index).fillna(0.0)
    return f
