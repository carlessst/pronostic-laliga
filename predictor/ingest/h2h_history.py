"""Històric ampli només per al cara a cara: Primera des de 1993-94 i Segona des de 1996-97 (Football-Data).

El model no fa servir aquests partits; serveixen per veure tots els enfrontaments entre dos equips, encara que
fos a Segona (per exemple, Racing i Deportivo hi han coincidit molts anys)."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from ..teams import UnknownTeamError, canonical_team
from .football_data import _num, _read

URL = "https://www.football-data.co.uk/mmz4281/{code}/{div}.csv"
DIVS = {"SP1": ("LaLiga", 1993), "SP2": ("Segona", 1996)}


def _code(y: int) -> str:
    return f"{y % 100:02d}{(y + 1) % 100:02d}"


def _canon(name: str) -> str | None:
    try:
        return canonical_team(str(name).strip())
    except UnknownTeamError:
        return None


def parse_rows(csv_text: str, competition: str) -> list[dict]:
    """Partits amb resultat on tots dos equips són coneguts (els de LaLiga actuals o recents)."""
    df = _read(csv_text)
    out = []
    for _, r in df.iterrows():
        h, a = _canon(r["HomeTeam"]), _canon(r["AwayTeam"])
        hg, ag = _num(r.get("FTHG")), _num(r.get("FTAG"))
        if not (h and a) or not (np.isfinite(hg) and np.isfinite(ag)):
            continue
        d = pd.to_datetime(r["Date"], dayfirst=True, errors="coerce")
        if pd.isna(d):
            continue
        out.append({"date": d.strftime("%Y-%m-%d"), "competition": competition, "home": h, "away": a,
                    "home_goals": int(hg), "away_goals": int(ag)})
    return out


def update(raw_dir: Path, out_path: Path, current_start_year: int, downloader: Callable[[str, Path], bool],
           first_model_year: int = 2005) -> pd.DataFrame:
    """Baixa (una vegada) les temporades antigues de Primera i totes les de Segona; refresca la de Segona actual.
    Les temporades de Primera des de `first_model_year` ja són a matches.csv i no es repeteixen."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for div, (comp, first) in DIVS.items():
        last = first_model_year - 1 if div == "SP1" else current_start_year
        for y in range(first, last + 1):
            dest = raw_dir / f"{div}_{_code(y)}.csv"
            if not dest.exists() or (div == "SP2" and y >= current_start_year - 1):
                try:
                    downloader(URL.format(code=_code(y), div=div), dest)
                except Exception:  # noqa: BLE001 - una temporada que falta no atura la resta
                    pass
            if dest.exists():
                rows += parse_rows(dest.read_text(encoding="utf-8", errors="ignore"), comp)
    df = pd.DataFrame(rows, columns=["date", "competition", "home", "away", "home_goals", "away_goals"])
    df = df.drop_duplicates().sort_values("date")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df
