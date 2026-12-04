"""openfootball/football.json → partits normalitzats."""
from __future__ import annotations

import pandas as pd

from ._common import local_to_utc, make_row, resolve, to_frame

URL = "https://raw.githubusercontent.com/openfootball/football.json/master/{season}/es.1.json"


def _ft(score):
    if isinstance(score, list) and len(score) == 2:
        return score
    if isinstance(score, dict) and isinstance(score.get("ft"), list):
        return score["ft"]
    return None


def parse_openfootball(raw: dict, season: str) -> tuple[pd.DataFrame, list[str]]:
    rows, errors = [], []
    for m in raw.get("matches", []):
        teams = resolve(m["team1"], m["team2"], errors)
        if teams is None:
            continue
        ft = _ft(m.get("score"))
        kickoff = local_to_utc(m["date"], m.get("time"), "Europe/Madrid")
        rnd = str(m.get("round", "")).split()[-1] if m.get("round") else None
        rows.append(make_row(season, kickoff, *teams, *(ft or (None, None)), source="openfootball",
                             round=int(rnd) if rnd and rnd.isdigit() else None))
    return to_frame(rows), errors
