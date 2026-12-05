"""Football-Data.co.uk (CSV) → partits normalitzats."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from ._common import local_to_utc, make_row, resolve, to_frame

RESULTS_URL = "https://www.football-data.co.uk/mmz4281/{code}/SP1.csv"
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"


def season_code(season: str) -> str:
    """'2026-27' -> '2627'."""
    return season[2:4] + season[5:7]


def _num(v):
    try:
        f = float(v)
        return f if np.isfinite(f) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _odds(r) -> dict:
    for prefix in ("Avg", "B365", "BW", "IW", "WH"):
        h, d, a = (_num(r.get(f"{prefix}{x}")) for x in "HDA")
        if all(np.isfinite([h, d, a])) and min(h, d, a) > 1:
            return {"odds_home": h, "odds_draw": d, "odds_away": a}
    return {}


def _read(csv_text: str) -> pd.DataFrame:
    text = csv_text.lstrip("﻿")
    df = pd.read_csv(io.StringIO(text), dtype=str, encoding_errors="ignore", on_bad_lines="skip")
    df.columns = [c.strip().lstrip("﻿") for c in df.columns]
    return df.dropna(subset=["HomeTeam", "AwayTeam", "Date"])


def _parse(df: pd.DataFrame, season: str, with_score: bool) -> tuple[pd.DataFrame, list[str]]:
    rows, errors = [], []
    for _, r in df.iterrows():
        teams = resolve(r["HomeTeam"], r["AwayTeam"], errors)
        if teams is None:
            continue
        kickoff = local_to_utc(r["Date"], r.get("Time"), "Europe/London", dayfirst=True)
        hg = _num(r.get("FTHG")) if with_score else np.nan
        ag = _num(r.get("FTAG")) if with_score else np.nan
        extra = dict(home_shots=_num(r.get("HS")), away_shots=_num(r.get("AS")),
                     home_xg=_num(r.get("HxG")), away_xg=_num(r.get("AxG")),
                     home_sot=_num(r.get("HST")), away_sot=_num(r.get("AST")),
                     home_ht_goals=_num(r.get("HTHG")), away_ht_goals=_num(r.get("HTAG")),
                     home_fouls=_num(r.get("HF")), away_fouls=_num(r.get("AF")),
                     home_corners=_num(r.get("HC")), away_corners=_num(r.get("AC")),
                     home_yellow=_num(r.get("HY")), away_yellow=_num(r.get("AY")),
                     home_red=_num(r.get("HR")), away_red=_num(r.get("AR")), **_odds(r))
        played = np.isfinite(hg) and np.isfinite(ag)
        rows.append(make_row(season, kickoff, *teams, hg if played else None, ag if played else None,
                             source="football-data", **extra))
    return to_frame(rows), errors


def parse_football_data(csv_text: str, season: str) -> tuple[pd.DataFrame, list[str]]:
    return _parse(_read(csv_text), season, with_score=True)


def parse_fixtures_csv(csv_text: str, season: str) -> tuple[pd.DataFrame, list[str]]:
    df = _read(csv_text)
    df = df[df["Div"].str.strip() == "SP1"]
    return _parse(df, season, with_score=False)
