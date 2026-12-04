"""Esquema comú de partits."""
from __future__ import annotations

from .teams import slugify

MATCH_COLUMNS: list[str] = [
    "fixture_id", "season", "kickoff_utc", "home", "away", "home_goals", "away_goals",
    "status", "source", "home_shots", "away_shots", "home_sot", "away_sot",
    "odds_home", "odds_draw", "odds_away", "home_xg", "away_xg", "round",
]


def make_fixture_id(season: str, home: str, away: str) -> str:
    return f"{season}_{slugify(home)}_{slugify(away)}"
