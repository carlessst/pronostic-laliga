"""Variables de context per partit: baixes i calendari (descans i acumulació de partits)."""
from __future__ import annotations

import numpy as np
import pandas as pd

COLUMNS = ["h_att", "a_att", "h_def", "a_def", "h_short", "a_short", "h_load", "a_load"]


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
    """`absences`: fixture_id, side (home/away), att_abs, def_abs."""
    f = schedule_features(matches, other)
    for c in ("h_att", "a_att", "h_def", "a_def"):
        f[c] = 0.0
    if absences is not None and len(absences):
        for val, (hc, ac) in (("att_abs", ("h_att", "a_att")), ("def_abs", ("h_def", "a_def"))):
            piv = absences.pivot_table(index="fixture_id", columns="side", values=val, aggfunc="first")
            f[hc] = piv.get("home", pd.Series(dtype=float)).reindex(f.index).fillna(0.0)
            f[ac] = piv.get("away", pd.Series(dtype=float)).reindex(f.index).fillna(0.0)
    return f


def quality_absences(matches: pd.DataFrame, profiles, absent_for) -> pd.DataFrame:
    """Per a cada partit i equip, pes de les baixes en atac i defensa. `absent_for(fixture_row, team)`
    retorna [(nom, probabilitat de no jugar)]."""
    ko = pd.to_datetime(matches.kickoff_utc, utc=True)
    from .quality import team_absence
    rows = []
    for r, t in zip(matches.itertuples(), ko):
        for side, team in (("home", r.home), ("away", r.away)):
            absent = absent_for(r, team)
            if not absent:
                continue
            att, dfn, detail = team_absence(profiles.at(team, t), absent)
            rows.append({"fixture_id": r.fixture_id, "side": side, "att_abs": round(att, 4), "def_abs": round(dfn, 4),
                         "detail": detail})
    return pd.DataFrame(rows, columns=["fixture_id", "side", "att_abs", "def_abs", "detail"])
