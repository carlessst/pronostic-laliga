"""Descarrega una sola vegada les convocatòries, posicions, gols i assistències de tots els partits
de LaLiga 2015/16–2025/26 de l'API pública d'ESPN -> data/external/espn_players.csv.gz.
S'executa a GitHub Actions (workflow «Històric ESPN»): ~4.200 peticions amb pauses."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from predictor.ingest import espn  # noqa: E402

OUT = ROOT / "data" / "external" / "espn_players.csv.gz"


def main(first: int = 2015, last: int = 2025) -> None:
    done = pd.read_csv(OUT, dtype={"event_id": str, "player": str}) if OUT.exists() else pd.DataFrame()
    have = set(done.event_id) if len(done) else set()
    rows = []
    for y in range(first, last + 1):
        season = f"{y}-{(y + 1) % 100:02d}"
        for month in [p.strftime("%Y%m") for p in pd.period_range(f"{y}-08", f"{y + 1}-07", freq="M")]:
            try:
                evs = espn._events(espn.http_get(f"esp.1/scoreboard?dates={month}"))
            except Exception as exc:  # noqa: BLE001
                print("scoreboard", month, exc)
                continue
            for e in evs:
                h, a = espn._canon(e["home"]), espn._canon(e["away"])
                if not (h and a and e["completed"]) or e["event_id"] in have:
                    continue
                try:
                    squad, cards = espn.parse_summary(espn.http_get(f"esp.1/summary?event={e['event_id']}"))
                except Exception as exc:  # noqa: BLE001
                    print("summary", e["event_id"], exc)
                    continue
                rows += espn.lineup_rows(e, season, h, a, squad, cards)
        print(season, "files acumulades", len(rows), flush=True)
        if rows:  # desa per temporades: si s'atura, es reprèn on era
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            have |= set(r["event_id"] for r in rows)
            rows = []
            OUT.parent.mkdir(parents=True, exist_ok=True)
            done.to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
