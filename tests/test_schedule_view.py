import pandas as pd

from predictor.site.schedule_view import team_calendar


def _league():
    rows = [
        ("S_a_b", "A", "B", "2026-11-23T20:00Z", "played", 2, 1),   # dilluns setmana anterior
        ("S_c_a", "C", "A", "2026-11-29T18:00Z", "played", 0, 0),   # diumenge setmana anterior
        ("S_a_d", "A", "D", "2026-12-06T18:00Z", "scheduled", None, None),  # el partit (diumenge)
        ("S_e_a", "E", "A", "2026-12-13T18:00Z", "scheduled", None, None),
    ]
    return pd.DataFrame([dict(fixture_id=f, home=h, away=a, kickoff_utc=pd.Timestamp(k), status=s, home_goals=hg,
                              away_goals=ag) for f, h, a, k, s, hg, ag in rows])


def _other():
    return pd.DataFrame([dict(competition="Champions League", date="2026-12-02T20:00Z", home="Ajax", away="A"),
                         dict(competition="Copa del Rei", date="2026-12-09T20:00Z", home="Zamora", away="A"),
                         dict(competition="Copa del Rei", date="2026-12-09T20:00Z", home="Zamora", away="Z")])


def test_three_full_weeks_monday_to_sunday():
    cal = team_calendar("A", pd.Timestamp("2026-12-06T18:00Z"), "S_a_d", _league(), _other())
    assert len(cal["weeks"]) == 3 and all(len(w) == 7 for w in cal["weeks"])
    assert cal["weeks"][0][0]["date"].isoformat() == "2026-11-23"  # dilluns de la setmana anterior
    assert cal["weeks"][2][6]["date"].isoformat() == "2026-12-13"  # diumenge de la setmana següent


def test_matches_placed_with_venue_competition_and_rest():
    cal = team_calendar("A", pd.Timestamp("2026-12-06T18:00Z"), "S_a_d", _league(), _other())
    games = [g for w in cal["weeks"] for d in w for g in d["games"]]
    assert [g["opp"] for g in games] == ["B", "C", "Ajax", "D", "Zamora", "E"]
    assert [g["home"] for g in games] == [True, False, False, True, False, False]
    this = [g for g in games if g["this"]][0]
    assert this["opp"] == "D" and this["rest_before"] == 4  # dimecres 2/12 -> diumenge 6/12
    assert [g for g in games if g["opp"] == "Ajax"][0]["comp"] == "Champions League"
    assert games[0]["score"] == "2-1"


def test_load_summary():
    cal = team_calendar("A", pd.Timestamp("2026-12-06T18:00Z"), "S_a_d", _league(), _other())
    assert cal["n_games"] == 6
    assert cal["rest_before"] == 4 and cal["rest_after"] == 3
    assert cal["games_14_before"] == 3  # 23/11, 29/11 i 2/12 (els 14 dies abans del partit)
    assert cal["level"] in ("descansat", "normal", "exigent", "molt exigent")
