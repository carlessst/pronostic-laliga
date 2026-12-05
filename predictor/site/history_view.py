"""Cara a cara entre dos equips i evolució de la posició a la classificació partit a partit."""
from __future__ import annotations

import pandas as pd

from .fmt import TZ


def _summary(rows: list[dict], a: str, n: int) -> dict:
    for x in rows:
        ga, gb = (x["hg"], x["ag"]) if x["home"] == a else (x["ag"], x["hg"])
        x["res_a"] = "V" if ga > gb else "E" if ga == gb else "D"
        x["local_date"] = x["kickoff"].tz_convert(TZ) if x["kickoff"].tzinfo else x["kickoff"].tz_localize("UTC").tz_convert(TZ)
    wins = sum(x["res_a"] == "V" for x in rows)
    draws = sum(x["res_a"] == "E" for x in rows)
    return {"games": rows[-n:][::-1], "n": len(rows), "wins_a": wins, "draws": draws, "wins_b": len(rows) - wins - draws,
            "goals_a": sum(x["hg"] if x["home"] == a else x["ag"] for x in rows),
            "goals_b": sum(x["ag"] if x["home"] == a else x["hg"] for x in rows),
            "since": rows[0]["kickoff"].year if rows else None}


def head_to_head(a: str, b: str, before, league: pd.DataFrame, other: pd.DataFrame | None, n: int = 5,
                 extra: pd.DataFrame | None = None) -> dict:
    """Enfrontaments entre `a` i `b` abans de `before`: {"liga": ..., "all": ...}, cada un amb els últims `n`
    partits i el balanç de tots els coneguts. `a` és el local del partit que es prediu (punt de vista del resum).
    Fonts: LaLiga (matches.csv des del 2005 i `extra` per a 1993-2005), Segona (`extra`, des del 1996) i
    Copa, Supercopa i Europa (`other`, des del 2015)."""
    before = pd.Timestamp(before)
    pair = lambda df: ((df.home == a) & (df.away == b)) | ((df.home == b) & (df.away == a))  # noqa: E731
    rows = []
    lg = league[(league.status == "played") & pair(league)]
    for r in lg.itertuples():
        if pd.Timestamp(r.kickoff_utc) < before:
            rows.append({"kickoff": pd.Timestamp(r.kickoff_utc), "comp": "LaLiga", "home": r.home, "away": r.away,
                         "hg": int(r.home_goals), "ag": int(r.away_goals)})
    first_liga = min((x["kickoff"] for x in rows), default=None)
    if extra is not None and len(extra):
        for r in extra[pair(extra)].itertuples():
            ko = pd.Timestamp(r.date, tz="UTC") + pd.Timedelta(hours=18)
            if ko >= before or (r.competition == "LaLiga" and first_liga is not None and ko >= first_liga - pd.Timedelta(days=30)):
                continue  # la LaLiga recent ja surt de matches.csv
            rows.append({"kickoff": ko, "comp": r.competition, "home": r.home, "away": r.away,
                         "hg": int(r.home_goals), "ag": int(r.away_goals)})
    if other is not None and len(other) and "home_goals" in other:
        for r in other[pair(other)].itertuples():
            if str(r.home_goals).strip() in ("", "nan") or not str(r.date):
                continue
            ko = pd.Timestamp(r.date)
            if ko < before:
                rows.append({"kickoff": ko, "comp": r.competition, "home": r.home, "away": r.away,
                             "hg": int(float(r.home_goals)), "ag": int(float(r.away_goals))})
    rows.sort(key=lambda x: x["kickoff"])
    liga = [dict(x) for x in rows if x["comp"] == "LaLiga"]
    out = {"all": _summary([dict(x) for x in rows], a, n), "liga": _summary(liga, a, n)}
    # compatibilitat: claus de primer nivell = totes les competicions
    out.update({k: v for k, v in out["all"].items()})
    out["total_known"] = out["all"]["n"]
    return out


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
