"""Descarrega una sola vegada les estadístiques d'equip (possessió, passades, entrades...) de tots els partits
de LaLiga 2015/16–2025/26 de l'API pública d'ESPN -> data/external/espn_team_stats_history.csv.gz.
Fa servir els identificadors de partit que ja hi ha a espn_players.csv.gz. Desa cada 400 partits."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from predictor.ingest import espn  # noqa: E402

OUT = ROOT / "data" / "external" / "espn_team_stats_history.csv.gz"


def main() -> None:
    ev = pd.read_csv(ROOT / "data" / "external" / "espn_players.csv.gz", dtype={"event_id": str},
                     usecols=["event_id", "fixture_id", "date"]).drop_duplicates("event_id")
    while True:
        before = pd.read_csv(OUT, dtype={"event_id": str}).event_id.nunique() if OUT.exists() else 0
        df = espn.update_team_stats(OUT, ev, limit=400)
        after = df.event_id.nunique()
        print("partits amb estadístiques:", after, "de", len(ev), flush=True)
        if after == before:
            break


if __name__ == "__main__":
    main()
