import pandas as pd

from predictor.ingest.espn import parse_summary, update_other_competitions


def _ev(eid, date, home, away, done=True):
    return {"id": eid, "date": date, "competitions": [{"status": {"type": {"completed": done}}, "competitors": [
        {"homeAway": "home", "team": {"id": "1", "displayName": home}},
        {"homeAway": "away", "team": {"id": "2", "displayName": away}}]}]}


def test_parse_summary_squad_and_cards():
    data = {"rosters": [{"team": {"displayName": "Barcelona"}, "roster": [
        {"starter": True, "athlete": {"id": "1", "displayName": "Lamine Yamal"}},
        {"starter": False, "athlete": {"id": "2", "displayName": "Suplent"}}]}],
        "keyEvents": [{"type": {"type": "yellow-card"}, "team": {"displayName": "Barcelona"},
                       "participants": [{"athlete": {"id": "1"}}]}]}
    squad, cards = parse_summary(data)
    assert squad[0] == {"team": "FC Barcelona", "player": "1", "name": "Lamine Yamal", "status": "start"}
    assert cards == [{"team": "FC Barcelona", "player": "1", "card": "yellow-card"}]


def test_other_competitions_cached_by_month(tmp_path):
    calls = []

    def fetch(path):
        calls.append(path)
        if path.startswith("uefa.champions") and "202610" in path:
            return {"events": [_ev("9", "2026-10-21T19:00Z", "Barcelona", "Bayern Munich")]}
        return {"events": []}

    cache = tmp_path / "other.csv"
    df = update_other_competitions(cache, pd.Timestamp("2026-11-15", tz="UTC"), fetch, start="2026-09")
    rows = df[df.date.astype(str).str.len() > 0]
    assert list(rows.home) == ["FC Barcelona"] and list(rows.competition) == ["Champions League"]
    n = len(calls)
    update_other_competitions(cache, pd.Timestamp("2026-11-15", tz="UTC"), fetch, start="2026-09")
    assert len(calls) - n == 2 * 5  # només es tornen a demanar els dos últims mesos
