import json

import numpy as np
import pandas as pd

from predictor.lineup_job import run
from predictor.predict import lineup_prediction, official_prediction
from predictor.schema import MATCH_COLUMNS, make_fixture_id


def _summary(home, away):
    def roster(team, prefix):
        return {"team": {"displayName": team}, "formation": "4-3-3",
                "roster": [{"starter": i < 11, "jersey": str(i + 1), "position": {"abbreviation": "G" if i == 0 else "CD-L"},
                            "athlete": {"id": f"{prefix}{i}", "displayName": f"{prefix} Jugador {i}"}} for i in range(16)]}
    return {"rosters": [roster(home, "H"), roster(away, "A")]}


def test_lineup_stage_prediction_is_written_and_kept_apart(league, tmp_path):
    now = league.kickoff_utc.max() + pd.Timedelta(days=10)
    ko = now + pd.Timedelta(minutes=50)
    row = {c: np.nan for c in MATCH_COLUMNS}
    row.update(fixture_id=make_fixture_id("S9", "T0", "T9"), season="S9", kickoff_utc=ko, home="T0", away="T9",
               status="scheduled", source="sim")
    m = pd.concat([league, pd.DataFrame([row])], ignore_index=True)
    d = tmp_path / "data"
    (d / "processed").mkdir(parents=True)
    m.to_csv(d / "processed" / "matches.csv", index=False)
    (d / "processed" / "status.json").write_text(json.dumps({"half_life_days": 365, "xg_weight": 0.0}))

    def fetch(path):
        if "scoreboard" in path:
            return {"events": [{"id": "77", "date": ko.isoformat(), "competitions": [{"status": {"type": {"completed": False}},
                    "competitors": [{"homeAway": "home", "team": {"id": "1", "displayName": "T0"}},
                                    {"homeAway": "away", "team": {"id": "2", "displayName": "T9"}}]}]}]}
        return _summary("T0", "T9")

    import predictor.ingest.espn as espn
    orig = espn._canon
    espn._canon = lambda n: n if n.startswith("T") else orig(n)
    try:
        paths = run(d, now, fetch)
        assert len(paths) == 1
        doc = json.loads(paths[0].read_text())
        assert doc["stage"] == "onze" and doc["lineups"]["T0"]["formation"] == "4-3-3"
        assert len([p for p in doc["lineups"]["T0"]["players"] if p["starter"]]) == 11
        assert run(d, now + pd.Timedelta(minutes=15), fetch) == []  # no es repeteix
        fid = make_fixture_id("S9", "T0", "T9")
        assert lineup_prediction(fid, ko, d / "predictions")["stage"] == "onze"
        assert official_prediction(fid, ko, d / "predictions") is None  # l'onze no és mai l'oficial
    finally:
        espn._canon = orig
