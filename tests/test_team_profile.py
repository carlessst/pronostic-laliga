import pandas as pd

from predictor.site.team_profile import comparison, long_table, profiles


def _m():
    rows = [("S_a_b", "A", "B", "2026-09-01", 2, 0, 10, 4, 5, 1), ("S_b_a", "B", "A", "2026-09-08", 1, 1, 8, 12, 3, 6),
            ("S_a_c", "A", "C", "2026-09-15", 0, 1, 15, 5, 4, 2), ("S_c_b", "C", "B", "2026-12-20", None, None, None, None, None, None)]
    return pd.DataFrame([dict(fixture_id=f, season="S", home=h, away=a, kickoff_utc=pd.Timestamp(d, tz="UTC"),
                              status="played" if hg is not None else "scheduled", home_goals=hg, away_goals=ag,
                              home_shots=hs, away_shots=as_, home_sot=hst, away_sot=ast, home_xg=None, away_xg=None)
                         for f, h, a, d, hg, ag, hs, as_, hst, ast in rows])


def _espn():
    return pd.DataFrame([dict(fixture_id="S_a_b", team="A", stat="possessionPct", value=60.0),
                         dict(fixture_id="S_a_b", team="B", stat="possessionPct", value=40.0),
                         dict(fixture_id="S_a_b", team="A", stat="passPct", value=0.85)])


def test_averages_and_derived_metrics():
    p = profiles(long_table(_m(), _espn(), "S"), pd.Timestamp("2026-10-01", tz="UTC"))
    a = p["A"]["all"]
    assert a["n"] == 3 and abs(a["gf"] - 1.0) < 1e-9 and abs(a["ga"] - 2 / 3) < 1e-9
    assert abs(a["pts"] - 4 / 3) < 1e-9  # victòria, empat, derrota
    assert abs(a["shot_acc"] - 100 * 15 / 37) < 1e-9 and abs(a["conv"] - 10 * 3 / 37) < 1e-9
    assert a["possessionPct"] == 60.0 and a["passPct"] == 85.0  # fracció d'ESPN passada a %
    assert p["A"]["home"]["n"] == 2 and p["A"]["away"]["n"] == 1
    assert abs(a["cs"] - 100 / 3) < 1e-9


def test_ranks_respect_direction_and_cutoff():
    p = profiles(long_table(_m(), _espn(), "S"), pd.Timestamp("2026-09-10", tz="UTC"))  # només 2 partits
    assert p["A"]["rank"]["gf"] == 1  # A: 3 gols en 2 partits; B: 1 en 2
    assert p["A"]["rank"]["ga"] == 1  # menys gols encaixats = millor
    assert "C" not in p


def test_comparison_rows():
    p = profiles(long_table(_m(), _espn(), "S"), pd.Timestamp("2026-10-01", tz="UTC"))
    rows = {r["key"]: r for r in comparison(p, "A", "B")}
    assert rows["gf"]["edge"] == 1 and rows["ga"]["edge"] in (1, -1, 0)
    assert rows["possessionPct"]["edge"] == 0  # mètrica neutra
    assert comparison(p, "A", "Z") == []


def test_derived_metrics():
    m = _m().assign(home_xg=[1.5, 0.5, 2.0, None], away_xg=[0.5, 1.5, 1.0, None])
    e = pd.DataFrame([dict(fixture_id="S_a_b", team=t, stat=s, value=v) for t, s, v in [
        ("A", "totalPasses", 500), ("B", "totalPasses", 300), ("A", "totalTackles", 10), ("A", "interceptions", 5),
        ("A", "foulsCommitted", 5), ("B", "totalTackles", 20), ("B", "interceptions", 10), ("B", "foulsCommitted", 10)]])
    p = profiles(long_table(m, e, "S"), pd.Timestamp("2026-10-01", tz="UTC"))
    a = p["A"]["all"]
    # A: xG a favor 1,5 + 1,5 + 2,0 = 5; en contra 0,5 + 0,5 + 1,0 = 2
    assert abs(a["xg_share"] - 100 * 5 / 7) < 1e-9
    assert abs(a["finishing"] - (3 - 5) / 3) < 1e-9  # 3 gols amb 5 d'xG en 3 partits
    assert abs(a["ppda"] - 300 / 20) < 1e-9  # passades del B / (entrades + intercepcions + faltes de l'A)
    assert abs(a["xg_per_shot"] - 5 / 37) < 1e-9


def test_goal_minutes_buckets_and_coverage():
    from predictor.site.team_profile import bucket, goal_minutes
    assert [bucket(x) for x in (1, 15, 16, 45, 46, 75, 90, 95)] == [0, 0, 1, 2, 3, 4, 5, 5]
    m = _m()
    g = pd.DataFrame([dict(fixture_id="S_a_b", team="A", minute=10), dict(fixture_id="S_a_b", team="A", minute=45),
                      dict(fixture_id="S_b_a", team="B", minute=80), dict(fixture_id="S_b_a", team="A", minute=88),
                      dict(fixture_id="S_a_c", team="C", minute=60)])
    r = goal_minutes(g, m, "A")
    assert r["n"] == 3 and r["scored"] == [1, 0, 1, 0, 0, 1] and r["conceded"] == [0, 0, 0, 1, 0, 1]
    assert goal_minutes(g, m, "A", before=pd.Timestamp("2026-09-05", tz="UTC"))["n"] == 1
