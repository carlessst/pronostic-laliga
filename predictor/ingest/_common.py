from __future__ import annotations

import numpy as np
import pandas as pd

from ..schema import MATCH_COLUMNS, make_fixture_id
from ..teams import UnknownTeamError, canonical_team


def local_to_utc(date: str, time: str | None, tz: str, dayfirst: bool = False) -> pd.Timestamp:
    t = time if isinstance(time, str) and time.strip() else "12:00"
    ts = pd.to_datetime(f"{date} {t}", dayfirst=dayfirst)
    return ts.tz_localize(tz, ambiguous=True, nonexistent="shift_forward").tz_convert("UTC")


def resolve(home: str, away: str, errors: list[str]) -> tuple[str, str] | None:
    try:
        return canonical_team(home), canonical_team(away)
    except UnknownTeamError as e:
        errors.append(f"Equip desconegut: {e.args[0]}")
        return None


def make_row(season: str, kickoff, home: str, away: str, hg, ag, source: str, **extra) -> dict:
    played = hg is not None and ag is not None and not (isinstance(hg, float) and np.isnan(hg))
    row = {c: np.nan for c in MATCH_COLUMNS}
    row.update(
        fixture_id=make_fixture_id(season, home, away), season=season, kickoff_utc=kickoff,
        home=home, away=away, home_goals=int(hg) if played else np.nan,
        away_goals=int(ag) if played else np.nan, status="played" if played else "scheduled",
        source=source,
    )
    row.update({k: v for k, v in extra.items() if k in MATCH_COLUMNS})
    return row


def to_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=MATCH_COLUMNS)
    if len(df):
        df["kickoff_utc"] = pd.to_datetime(df["kickoff_utc"], utc=True)
    return df
