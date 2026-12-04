"""data/external/known_out_history.csv: jugadors lesionats, sancionats o absents a cada jornada de LaLiga
2015/16–2025/26 (conjunt de dades obert availability-data, Transfermarkt)."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from predictor.teams import canonical_team  # noqa: E402


def main(raw_dir: str) -> None:
    rows = []
    for f in sorted(Path(raw_dir).glob("*/*.json")):
        d = json.loads(f.read_text())
        y = int(d["season"])
        season, team = f"{y}-{(y + 1) % 100:02d}", canonical_team(d["club"])
        for c in d["competitions"]:
            if c["code"] != "ES1":
                continue
            for p in c["players"]:
                for m in p["matches"]:
                    if str(m["round"]).isdigit() and m["status"] in ("injured", "suspended", "absent"):
                        rows.append((season, team, int(m["round"]), p["name"], m["status"]))
    out = pd.DataFrame(rows, columns=["season", "team", "round", "name", "status"]).drop_duplicates()
    out.to_csv(ROOT / "data" / "external" / "known_out_history.csv", index=False)
    print(len(out), "baixes")


if __name__ == "__main__":
    main(sys.argv[1])
