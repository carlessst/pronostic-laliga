"""Cara a cara entre dos equips i evolució de la posició a la classificació partit a partit."""
from __future__ import annotations

import pandas as pd

from .fmt import TZ


def head_to_head(a: str, b: str, before, league: pd.DataFrame, other: pd.DataFrame | None, n: int = 5) -> dict:
    """Últims `n` partits entre `a` i `b` abans de `before`, de qualsevol competició amb resultat conegut.
    `a` és l'equip local del partit que es prediu: el resum es dona des del seu punt de vista."""
    before = pd.Timestamp(before)
    rows = []
    lg = league[(league.status == "played") & (((league.home == a) & (league.away == b)) | ((league.home == b) & (league.away == a)))]
    for r in lg.itertuples():
        if pd.Timestamp(r.kickoff_utc) < before:
            rows.append({"kickoff": pd.Timestamp(r.kickoff_utc), "comp": "LaLiga", "home": r.home, "away": r.away,
                         "hg": int(r.home_goals), "ag": int(r.away_goals), "fid": r.fixture_id})
    if other is not None and len(other) and "home_goals" in other:
        o = other[((other.home == a) & (other.away == b)) | ((other.home == b) & (other.away == a))]
        for r in o.itertuples():
            if str(r.home_goals).strip() in ("", "nan") or not str(r.date):
                continue
            ko = pd.Timestamp(r.date)
            if ko < before:
                rows.append({"kickoff": ko, "comp": r.competition, "home": r.home, "away": r.away,
                             "hg": int(float(r.home_goals)), "ag": int(float(r.away_goals)), "fid": None})
    rows.sort(key=lambda x: x["kickoff"])
    last = rows[-n:][::-1]
    for x in last:
        ga, gb = (x["hg"], x["ag"]) if x["home"] == a else (x["ag"], x["hg"])
        x["res_a"] = "V" if ga > gb else "E" if ga == gb else "D"
        x["local_date"] = x["kickoff"].tz_convert(TZ)
    wins_a = sum(x["res_a"] == "V" for x in last)
    draws = sum(x["res_a"] == "E" for x in last)
    goals_a = sum(x["hg"] if x["home"] == a else x["ag"] for x in last)
    goals_b = sum(x["ag"] if x["home"] == a else x["hg"] for x in last)
    return {"games": last, "wins_a": wins_a, "draws": draws, "wins_b": len(last) - wins_a - draws,
            "goals_a": goals_a, "goals_b": goals_b, "total_known": len(rows)}


def positions_by_match(league: pd.DataFrame, season: str, before) -> dict[str, list[tuple[int, int, str]]]:
    """equip -> [(k, posició després del seu k-è partit, data)], amb la classificació al final d'aquell dia
    (tots els partits jugats fins llavors). Desempat: punts, diferència de gols, gols a favor."""
    before = pd.Timestamp(before)
    s = league[(league.season == season) & (league.status == "played")].copy()
    s = s[pd.to_datetime(s.kickoff_utc, utc=True) < before]
    teams = sorted(set(league[league.season == season].home) | set(league[league.season == season].away))
    tab = {t: [0, 0, 0, 0] for t in teams}  # punts, gols a favor, gols en contra, partits
    out: dict[str, list] = {t: [] for t in teams}
    s["_day"] = pd.to_datetime(s.kickoff_utc, utc=True).dt.tz_convert(TZ).dt.date
    for day, g in s.sort_values("kickoff_utc").groupby("_day", sort=True):
        played = set()
        for r in g.itertuples():
            hg, ag = int(r.home_goals), int(r.away_goals)
            for t, f, c in ((r.home, hg, ag), (r.away, ag, hg)):
                tab[t][0] += 3 if f > c else 1 if f == c else 0
                tab[t][1] += f
                tab[t][2] += c
                tab[t][3] += 1
                played.add(t)
        order = sorted(teams, key=lambda t: (-tab[t][0], -(tab[t][1] - tab[t][2]), -tab[t][1], t))
        pos = {t: i + 1 for i, t in enumerate(order)}
        for t in played:
            out[t].append((tab[t][3], pos[t], day.isoformat()))
    return out
