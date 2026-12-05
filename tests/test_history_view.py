import pandas as pd

from predictor.site.history_view import head_to_head, positions_by_match


def _league():
    rows = [("S1_a_b", "S1", "A", "B", "2025-01-10T20:00Z", 2, 0), ("S1_b_a", "S1", "B", "A", "2025-05-10T20:00Z", 1, 1),
            ("S2_c_a", "S2", "C", "A", "2026-09-01T18:00Z", 0, 3), ("S2_b_c", "S2", "B", "C", "2026-09-01T20:00Z", 1, 0),
            ("S2_a_b", "S2", "A", "B", "2026-09-08T18:00Z", 0, 1), ("S2_c_b", "S2", "C", "B", "2026-09-15T18:00Z", None, None)]
    return pd.DataFrame([dict(fixture_id=f, season=s, home=h, away=a, kickoff_utc=pd.Timestamp(k),
                              status="played" if hg is not None else "scheduled", home_goals=hg, away_goals=ag)
                         for f, s, h, a, k, hg, ag in rows])


def _other():
    return pd.DataFrame([dict(competition="Copa del Rei", date="2025-02-05T20:00Z", home="B", away="A", home_goals="3", away_goals="2"),
                         dict(competition="Copa del Rei", date="2027-01-05T20:00Z", home="B", away="A", home_goals="", away_goals="")])


def test_head_to_head_all_competitions_from_home_team_view():
    h = head_to_head("A", "B", pd.Timestamp("2026-12-01", tz="UTC"), _league(), _other())
    assert [g["comp"] for g in h["games"]] == ["LaLiga", "LaLiga", "Copa del Rei", "LaLiga"]  # del més recent al més antic
    assert [g["res_a"] for g in h["games"]] == ["D", "E", "D", "V"]
    assert (h["wins_a"], h["draws"], h["wins_b"]) == (1, 1, 2)
    assert (h["goals_a"], h["goals_b"]) == (5, 5)


def test_head_to_head_respects_cutoff_and_limit():
    h = head_to_head("A", "B", pd.Timestamp("2025-03-01", tz="UTC"), _league(), _other(), n=1)
    assert len(h["games"]) == 1 and h["games"][0]["comp"] == "Copa del Rei" and h["total_known"] == 2


def test_positions_after_each_match():
    p = positions_by_match(_league(), "S2", pd.Timestamp("2026-12-01", tz="UTC"))
    # 1/9: A guanya 0-3 a C, B guanya 1-0 a C -> A 1r (més DG), B 2n, C 3r
    assert p["A"][0] == (1, 1, "2026-09-01") and p["B"][0] == (1, 2, "2026-09-01") and p["C"][0][1] == 3
    # 8/9: B guanya a A -> B 6 punts 1r, A 3 punts 2n
    assert p["B"][1] == (2, 1, "2026-09-08") and p["A"][1] == (2, 2, "2026-09-08")
    assert len(p["C"]) == 1  # el partit del 15/9 no s'ha jugat


def test_head_to_head_with_older_seasons_and_second_division():
    extra = pd.DataFrame([dict(date="1999-09-12", competition="Segona", home="A", away="B", home_goals=2, away_goals=1),
                          dict(date="2001-03-04", competition="LaLiga", home="B", away="A", home_goals=0, away_goals=0),
                          dict(date="2025-01-10", competition="LaLiga", home="A", away="B", home_goals=2, away_goals=0)])
    h = head_to_head("A", "B", pd.Timestamp("2026-12-01", tz="UTC"), _league(), _other(), extra=extra)
    assert h["all"]["n"] == 6 and h["all"]["since"] == 1999  # el duplicat de LaLiga 2025 no es compta dues vegades
    assert h["liga"]["n"] == 4 and all(g["comp"] == "LaLiga" for g in h["liga"]["games"])
    assert (h["all"]["wins_a"], h["all"]["draws"], h["all"]["wins_b"]) == (2, 2, 2)
