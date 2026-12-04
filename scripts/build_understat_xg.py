"""Construeix data/external/understat_xg.csv (xG per partit de LaLiga, 2014/15–2024/25) a partir de
l'arxiu públic de tirs d'Understat que publica worldfootballR_data a GitHub.

Només cal executar-lo una vegada (o quan s'actualitzi l'arxiu): pip install pyreadr
"""
import sys
import urllib.request
from pathlib import Path

import pandas as pd
import pyreadr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predictor.teams import canonical_team  # noqa: E402
from predictor.schema import make_fixture_id  # noqa: E402

URL = "https://github.com/JaseZiv/worldfootballR_data/releases/download/understat_shots/la_liga_shot_data.rds"
OUT = Path(__file__).resolve().parents[1] / "data" / "external" / "understat_xg.csv"


def main(rds_path: str | None = None) -> None:
    if rds_path is None:
        rds_path = "/tmp/la_liga_shot_data.rds"
        urllib.request.urlretrieve(URL, rds_path)
    shots = list(pyreadr.read_r(rds_path).values())[0]
    shots["xG"] = shots["xG"].astype(float)
    shots["xG"] = shots["xG"].fillna(0.0)
    # a partir del 2022/23 l'arxiu fa servir la columna home_away en lloc de h_a
    shots["h_a"] = shots["h_a"].fillna(shots["home_away"])
    info = shots.drop_duplicates("match_id").set_index("match_id")
    side = (shots.groupby(["match_id", "h_a"])["xG"].sum().unstack(fill_value=0.0)
            .reindex(info.index, fill_value=0.0))
    rows = []
    for mid, r in info.iterrows():
        y = int(r["season"])
        season = f"{y}-{(y + 1) % 100:02d}"
        home, away = canonical_team(r["home_team"]), canonical_team(r["away_team"])
        rows.append({"fixture_id": make_fixture_id(season, home, away), "season": season, "home": home, "away": away,
                     "home_xg": round(float(side.loc[mid].get("h", 0.0)), 3),
                     "away_xg": round(float(side.loc[mid].get("a", 0.0)), 3)})
    out = pd.DataFrame(rows).sort_values("fixture_id")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"{len(out)} partits -> {OUT}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
