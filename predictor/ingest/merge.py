"""Fusió de fonts amb prioritats."""
from __future__ import annotations

import pandas as pd

from ..schema import MATCH_COLUMNS

_SOURCE_RANK = {"football-data": 0, "espn": 1, "openfootball": 2}


def merge_sources(frames: list[pd.DataFrame]) -> tuple[pd.DataFrame, list[str]]:
    """Una fila per fixture_id. Prioritat: jugat > programat; Football-Data > openfootball.

    Les quotes i estadístiques que falten a la fila guanyadora s'omplen amb les d'altres fonts.
    """
    frames = [f for f in frames if f is not None and len(f)]
    if not frames:
        return pd.DataFrame(columns=MATCH_COLUMNS), []
    df = pd.concat(frames, ignore_index=True)
    df["_played"] = (df["status"] != "played").astype(int)
    df["_src"] = df["source"].map(_SOURCE_RANK).fillna(9)
    df = df.sort_values(["fixture_id", "_played", "_src"])
    errors: list[str] = []
    stats = ["home_shots", "away_shots", "home_sot", "away_sot", "odds_home", "odds_draw", "odds_away",
             "home_xg", "away_xg", "round", "home_ht_goals", "away_ht_goals", "home_fouls", "away_fouls",
             "home_corners", "away_corners", "home_yellow", "away_yellow", "home_red", "away_red"]
    filled = df.groupby("fixture_id", sort=False)[stats].transform("first")
    df[stats] = df[stats].fillna(filled)
    out = df.drop_duplicates("fixture_id", keep="first")
    # conflictes de marcador entre fonts
    played = df[df.status == "played"].groupby("fixture_id")[["home_goals", "away_goals"]].nunique()
    for fid in played[(played > 1).any(axis=1)].index:
        errors.append(f"Marcador diferent entre fonts: {fid}")
    out = out.drop(columns=["_played", "_src"]).sort_values(["kickoff_utc", "fixture_id"])
    return out.reset_index(drop=True)[MATCH_COLUMNS], errors
