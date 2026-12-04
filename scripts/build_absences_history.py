"""Construeix data/external/absences_history.csv: baixes de jugadors importants per partit de LaLiga
(2015/16–2025/26) a partir del conjunt de dades obert withqwerty/availability-data (convocatòries
de cada jornada segons Transfermarkt). Ús: python scripts/build_absences_history.py <carpeta raw/ES1>"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from predictor.availability import absence_features  # noqa: E402
from predictor.teams import canonical_team  # noqa: E402

STATUS = {"starting": "start", "bench": "bench", "sub_in": "bench", "not_at_club": "left",
          "injured": "known_out", "suspended": "known_out", "absent": "known_out"}


def main(raw_dir: str, mode: str = "known") -> None:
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
                    if str(m["round"]).isdigit():
                        rows.append((season, team, int(m["round"]), p["tmId"], p["name"], STATUS.get(m["status"], "out")))
    long = pd.DataFrame(rows, columns=["season", "team", "idx", "player", "name", "status"])
    feats = absence_features(long, mode=mode)
    matches = pd.read_csv(ROOT / "data" / "processed" / "matches.csv").dropna(subset=["round"])
    matches["round"] = matches["round"].astype(int)
    out = []
    for side in ("home", "away"):
        j = feats.merge(matches[["fixture_id", "season", "round", side]], left_on=["season", "team", "idx"],
                        right_on=["season", side, "round"])
        out.append(pd.DataFrame({"fixture_id": j.fixture_id, "side": side, "absent_imp": j.absent_imp.round(3),
                                 "n_absent": j.n_absent}))
    res = pd.concat(out).sort_values(["fixture_id", "side"])
    dest = ROOT / "data" / "external" / "absences_history.csv"
    if "absent_names" in res:
        res = res.drop(columns=["absent_names"])
    res.to_csv(dest, index=False)
    print(f"{len(res)} files ({res.fixture_id.nunique()} partits) -> {dest}")
    print(res.groupby(res.fixture_id.str[:7]).absent_imp.mean().round(2).to_dict())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "known")
