"""Esquema comú de partits."""
from __future__ import annotations

from .teams import slugify

MATCH_COLUMNS: list[str] = [
    "fixture_id", "season", "kickoff_utc", "home", "away", "home_goals", "away_goals",
    "status", "source", "home_shots", "away_shots", "home_sot", "away_sot",
    "odds_home", "odds_draw", "odds_away", "home_xg", "away_xg", "round",
    "home_ht_goals", "away_ht_goals", "home_fouls", "away_fouls", "home_corners", "away_corners",
    "home_yellow", "away_yellow", "home_red", "away_red",
]


def make_fixture_id(season: str, home: str, away: str) -> str:
    return f"{season}_{slugify(home)}_{slugify(away)}"
