"""xG històric (Understat, 2014/15–2024/25) afegit als partits que no en porten."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DEFAULT = Path(__file__).resolve().parents[2] / "data" / "external" / "understat_xg.csv"


def attach_external_xg(matches: pd.DataFrame, path: Path = DEFAULT) -> pd.DataFrame:
    if not Path(path).exists():
        return matches
    ext = pd.read_csv(path).set_index("fixture_id")[["home_xg", "away_xg"]]
    out = matches.copy()
    for col in ("home_xg", "away_xg"):
        if col not in out:
            out[col] = float("nan")
        out[col] = out[col].fillna(out["fixture_id"].map(ext[col]))
    return out
