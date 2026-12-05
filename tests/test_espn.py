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
    assert {k: squad[0][k] for k in ("team", "player", "name", "status", "pos")} == {
        "team": "FC Barcelona", "player": "1", "name": "Lamine Yamal", "status": "start", "pos": ""}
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
    assert len(calls) - n == 3 * 5  # només es tornen a demanar el mes anterior, l'actual i el vinent


def test_laliga_results_from_espn():
    from predictor.ingest.espn import laliga_matches
    ev = _ev("1", "2026-12-04T20:00Z", "Alavés", "Espanyol")
    ev["competitions"][0]["competitors"][0]["score"] = "2"
    ev["competitions"][0]["competitors"][1]["score"] = "1"
    fut = _ev("2", "2026-12-12T20:00Z", "Barcelona", "Celta", done=False)

    def fetch(path):
        return {"events": [ev, fut]} if "202612" in path else {"events": []}

    df = laliga_matches("2026-27", pd.Timestamp("2026-12-05", tz="UTC"), fetch).set_index("fixture_id")
    r = df.loc["2026-27_alaves_espanyol"]
    assert (r.home_goals, r.away_goals, r.status, r.source) == (2, 1, "played", "espn")
    assert df.loc["2026-27_fc-barcelona_celta"].status == "scheduled"


def test_parse_summary_keeps_number_formation_and_subs():
    data = {"rosters": [{"team": {"displayName": "Barcelona"}, "formation": "4-3-3", "roster": [
        {"starter": True, "jersey": "10", "formationPlace": "11", "position": {"abbreviation": "RW"},
         "athlete": {"id": "1", "displayName": "Lamine Yamal", "shortName": "L. Yamal"}},
        {"starter": False, "subbedIn": True, "jersey": "21", "athlete": {"id": "2", "displayName": "Frenkie de Jong"}}]}]}
    squad, _ = parse_summary(data)
    assert squad[0]["number"] == "10" and squad[0]["short"] == "L. Yamal" and squad[0]["formation"] == "4-3-3"
    assert squad[0]["subbed_in"] is False and squad[1]["subbed_in"] is True
