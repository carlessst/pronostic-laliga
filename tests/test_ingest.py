from pathlib import Path

import pandas as pd

from predictor.ingest.football_data import parse_fixtures_csv, parse_football_data
from predictor.ingest.merge import merge_sources
from predictor.ingest.openfootball import parse_openfootball
from predictor.schema import MATCH_COLUMNS

FD = Path(__file__).parent / "fixtures" / "football_data"

OF_RAW = {"matches": [
    {"round": "Matchday 5", "date": "2026-09-20", "time": "21:00", "team1": "Real Madrid CF",
     "team2": "FC Barcelona", "score": {"ht": [1, 0], "ft": [2, 2]}},
    {"round": "Matchday 2", "date": "2026-08-22", "time": "19:30", "team1": "Valencia CF",
     "team2": "RC Celta de Vigo", "score": [0, 0]},
    {"round": "Matchday 20", "date": "2027-01-10", "team1": "Sevilla FC", "team2": "Getafe CF"},
    {"round": "Matchday 20", "date": "2027-01-10", "team1": "Ningú CF", "team2": "Getafe CF"},
]}


def test_openfootball_times_and_status():
    df, errors = parse_openfootball(OF_RAW, "2026-27")
    assert list(df.columns) == MATCH_COLUMNS
    r = df.set_index("fixture_id").loc["2026-27_real-madrid_fc-barcelona"]
    assert r.kickoff_utc == pd.Timestamp("2026-09-20T19:00Z")
    assert (r.home_goals, r.away_goals, r.status) == (2, 2, "played")
    v = df.set_index("fixture_id").loc["2026-27_valencia_celta"]
    assert (v.home_goals, v.away_goals, v.status) == (0, 0, "played")
    s = df.set_index("fixture_id").loc["2026-27_sevilla_getafe"]
    assert s.status == "scheduled"
    assert s.kickoff_utc == pd.Timestamp("2027-01-10T11:00Z")  # 12:00 Madrid (hivern)
    assert len(df) == 3 and errors == ["Equip desconegut: Ningú CF"]


def test_football_data_results():
    df, errors = parse_football_data((FD / "SP1_2627.csv").read_text(), "2026-27")
    r = df.set_index("fixture_id").loc["2026-27_real-madrid_fc-barcelona"]
    assert r.kickoff_utc == pd.Timestamp("2026-09-20T19:00Z")  # 20:00 Londres (BST)
    assert (r.home_shots, r.away_sot, r.odds_home) == (15, 5, 2.05)
    a = df.set_index("fixture_id").loc["2026-27_alaves_getafe"]
    assert a.odds_draw == 3.05
    assert len(df) == 2 and errors == ["Equip desconegut: Desconegut"]


def test_football_data_old_format_without_time_uses_b365():
    df, _ = parse_football_data((FD / "SP1_0506.csv").read_text(), "2005-06")
    r = df.iloc[0]
    assert r.kickoff_utc == pd.Timestamp("2005-08-27T11:00Z")  # 12:00 Londres (BST)
    assert r.odds_home == 6.0


def test_fixtures_csv_only_laliga():
    df, _ = parse_fixtures_csv((FD / "fixtures.csv").read_text(), "2026-27")
    assert list(df.fixture_id) == ["2026-27_atletico-de-madrid_real-betis"]
    assert df.iloc[0].status == "scheduled"
    assert df.iloc[0].kickoff_utc == pd.Timestamp("2026-12-05T20:00Z")


def test_merge_prefers_football_data_and_played():
    of, _ = parse_openfootball(OF_RAW, "2026-27")
    fd, _ = parse_football_data((FD / "SP1_2627.csv").read_text(), "2026-27")
    merged, errors = merge_sources([of, fd])
    r = merged.set_index("fixture_id").loc["2026-27_real-madrid_fc-barcelona"]
    assert r.source == "football-data" and r.odds_home == 2.05
    assert merged.fixture_id.is_unique
    assert merged.kickoff_utc.is_monotonic_increasing
    assert errors == []


def test_xg_and_round_are_parsed_and_merged():
    csv = ("Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,HxG,AxG\n"
           "SP1,20/09/2026,20:00,Real Madrid,Barcelona,2,2,1.85,0.92\n")
    fd, _ = parse_football_data(csv, "2026-27")
    of, _ = parse_openfootball(OF_RAW, "2026-27")
    merged, _ = merge_sources([of, fd])
    r = merged.set_index("fixture_id").loc["2026-27_real-madrid_fc-barcelona"]
    assert (r.home_xg, r.away_xg, r["round"]) == (1.85, 0.92, 5)
