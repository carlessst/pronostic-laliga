import numpy as np
import pandas as pd

from predictor.models.base import Forecast
from predictor.standings import expected_points, simulate_season


class Fixed:
    """Model fals: el local sempre guanya 1-0 amb probabilitat 1."""
    def predict(self, home, away):
        g = np.zeros((11, 11)); g[1, 0] = 1.0
        return Forecast(1.0, 0.0, 0.0, 1.0, 0.1, g)


def _season(played: bool):
    rows = []
    teams = ["A", "B", "C"]
    k = 0
    for h in teams:
        for a in teams:
            if h != a:
                rows.append(dict(fixture_id=f"S_{h}_{a}", season="S", home=h, away=a,
                                 kickoff_utc=pd.Timestamp("2026-09-01", tz="UTC") + pd.Timedelta(days=k),
                                 status="played" if played and k < 2 else "scheduled",
                                 home_goals=2 if played and k < 2 else np.nan, away_goals=0 if played and k < 2 else np.nan))
                k += 1
    return pd.DataFrame(rows)


def test_simulation_with_deterministic_model():
    m = _season(played=False)
    out = simulate_season(m, Fixed(), "S", pd.Timestamp("2026-08-01", tz="UTC"), n=200, seed=1)
    # cada equip guanya els 2 partits a casa: 6 punts tots, empat a punts i diferència -> repartit
    assert {r["team"]: r["mean_points"] for r in out} == {"A": 6, "B": 6, "C": 6}
    assert abs(sum(r["p_first"] for r in out) - 1) < 1e-9


def test_simulation_keeps_played_results():
    m = _season(played=True)
    out = {r["team"]: r for r in simulate_season(m, Fixed(), "S", pd.Timestamp("2026-09-10", tz="UTC"), n=50)}
    assert out["A"]["points_now"] == 6  # A ha guanyat els seus 2 partits jugats
    assert out["A"]["mean_points"] == 6 and out["B"]["mean_points"] == 6 and out["B"]["points_now"] == 0


def test_expected_points_from_probabilities():
    m = _season(played=True)
    probs = {"S_A_B": (0.5, 0.3, 0.2), "S_A_C": (0.6, 0.2, 0.2)}
    rows = {r["team"]: r for r in expected_points(m, "S", pd.Timestamp("2026-09-10", tz="UTC"), lambda fid: probs.get(fid))}
    assert abs(rows["A"]["xpts"] - (0.5 * 3 + 0.3 + 0.6 * 3 + 0.2)) < 1e-9
    assert abs(rows["B"]["xpts"] - (0.2 * 3 + 0.3)) < 1e-9
    assert rows["A"]["pts"] == 6


def test_simulation_adds_fixtures_missing_from_calendar():
    # només es coneixen 2 dels 6 partits (calendari publicat parcialment): els 4 que falten
    # s'han de simular igualment, perquè cada equip juga contra tots a casa i a fora
    m = _season(played=False).iloc[:2]
    out = {r["team"]: r for r in simulate_season(m, Fixed(), "S", pd.Timestamp("2026-08-01", tz="UTC"), n=50)}
    assert sum(r["mean_points"] for r in out.values()) == 6 * 3
    assert all(r["matches_total"] == 4 for r in out.values())


def test_xpts_from_match_xg():
    from predictor.standings import xg_outcome_probs
    ph, pd_, pa = xg_outcome_probs(2.0, 0.5)
    assert abs(ph + pd_ + pa - 1) < 1e-6 and ph > 0.6 and pa < 0.15
    m = _season(played=True).assign(home_xg=[2.0, 1.0, None, None, None, None], away_xg=[0.5, 1.0, None, None, None, None])
    rows = {r["team"]: r for r in expected_points(m, "S", pd.Timestamp("2026-09-10", tz="UTC"), lambda fid: None)}
    ph1, pd1, _ = xg_outcome_probs(2.0, 0.5)
    ph2, pd2, _ = xg_outcome_probs(1.0, 1.0)
    assert abs(rows["A"]["xpts_xg"] - (3 * ph1 + pd1 + 3 * ph2 + pd2)) < 1e-9
