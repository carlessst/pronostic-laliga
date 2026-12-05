"""Calendari de tres setmanes (l'anterior, la del partit i la següent) de cada equip, amb totes les competicions."""
from __future__ import annotations

import datetime as dt

import pandas as pd

from .fmt import TZ

COMP_SHORT = {"LaLiga": "Lliga", "Champions League": "Champions", "Europa League": "Europa",
              "Conference League": "Conference", "Copa del Rei": "Copa", "Supercopa": "Supercopa"}


def _local_date(ts) -> dt.date:
    return pd.Timestamp(ts).tz_convert(TZ).date()


def _games(team: str, league: pd.DataFrame, other: pd.DataFrame | None) -> list[dict]:
    out = []
    lg = league[(league.home == team) | (league.away == team)]
    for r in lg.itertuples():
        home = r.home == team
        played = r.status == "played" and pd.notna(r.home_goals)
        score = None
        if played:
            f, c = (int(r.home_goals), int(r.away_goals)) if home else (int(r.away_goals), int(r.home_goals))
            score = f"{f}-{c}"
        out.append({"fid": r.fixture_id, "kickoff": pd.Timestamp(r.kickoff_utc), "opp": r.away if home else r.home,
                    "home": home, "comp": "LaLiga", "score": score})
    if other is not None and len(other):
        o = other[(other.home == team) | (other.away == team)]
        for r in o.itertuples():
            if not str(r.date):
                continue
            home = r.home == team
            out.append({"fid": None, "kickoff": pd.Timestamp(r.date), "opp": r.away if home else r.home,
                        "home": home, "comp": r.competition, "score": None})
    out.sort(key=lambda g: g["kickoff"])
    # el mateix partit pot venir de dues fonts: es queda el primer
    dedup = []
    for g in out:
        if dedup and dedup[-1]["opp"] == g["opp"] and _local_date(dedup[-1]["kickoff"]) == _local_date(g["kickoff"]):
            continue
        dedup.append(g)
    return dedup


def rest_class(days: int | None) -> str:
    """Escala de color segons els dies de descans abans d'un partit."""
    if days is None:
        return "r-none"
    if days <= 3:
        return "r-1"
    if days == 4:
        return "r-2"
    if days <= 6:
        return "r-3"
    return "r-4"


def team_calendar(team: str, kickoff, fixture_id: str, league: pd.DataFrame, other: pd.DataFrame | None) -> dict:
    kickoff = pd.Timestamp(kickoff)
    day0 = _local_date(kickoff)
    monday = day0 - dt.timedelta(days=day0.weekday()) - dt.timedelta(days=7)
    end = monday + dt.timedelta(days=20)
    games = _games(team, league, other)
    for k, g in enumerate(games):
        g["date"] = _local_date(g["kickoff"])
        g["rest_before"] = (g["date"] - games[k - 1]["date"]).days if k else None
        g["this"] = g["fid"] == fixture_id
        g["rest_class"] = rest_class(g["rest_before"])
        g["comp_short"] = COMP_SHORT.get(g["comp"], g["comp"])
    idx = next((k for k, g in enumerate(games) if g["this"]), None)
    if idx is None:  # el partit encara no és al calendari (no hauria de passar)
        games.append({"fid": fixture_id, "kickoff": kickoff, "date": day0, "opp": "", "home": True, "comp": "LaLiga",
                      "score": None, "this": True, "rest_before": None, "rest_class": "r-none", "comp_short": "Lliga"})
        games.sort(key=lambda g: g["kickoff"])
        idx = next(k for k, g in enumerate(games) if g["this"])
    this = games[idx]
    by_day: dict[dt.date, list] = {}
    for g in games:
        if monday <= g["date"] <= end:
            by_day.setdefault(g["date"], []).append(g)
    weeks = [[{"date": monday + dt.timedelta(days=7 * w + d), "games": by_day.get(monday + dt.timedelta(days=7 * w + d), []),
               "is_match_day": monday + dt.timedelta(days=7 * w + d) == day0}
              for d in range(7)] for w in range(3)]
    window = [g for g in games if monday <= g["date"] <= end]
    before14 = [g for g in games[:idx] if (day0 - g["date"]).days <= 14]
    rest_before = this["rest_before"]
    rest_after = (games[idx + 1]["date"] - day0).days if idx + 1 < len(games) else None
    n = len(window)
    rb = rest_before if rest_before is not None else 99
    if rb <= 2 or len(before14) >= 5 or n >= 8:
        level = "molt exigent"
    elif rb <= 3 or len(before14) >= 3 or n >= 6:
        level = "exigent"
    elif rb >= 7 and len(before14) <= 1:
        level = "descansat"
    else:
        level = "normal"
    return {"team": team, "weeks": weeks, "n_games": n, "rest_before": rest_before, "rest_after": rest_after,
            "games_14_before": len(before14), "level": level,
            "other_comps": sorted({g["comp_short"] for g in window if g["comp"] != "LaLiga"})}
