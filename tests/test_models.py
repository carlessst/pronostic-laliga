import numpy as np
import pandas as pd
import pytest

from predictor.models.baselines import FrequencyModel
from predictor.models.dixon_coles import DixonColesModel
from predictor.models.elo import EloModel
from predictor.models.poisson import PoissonModel

FACTORIES = [FrequencyModel, EloModel, PoissonModel, DixonColesModel]


def _as_of(league):
    return league.kickoff_utc.iloc[-1] + pd.Timedelta(days=1)


@pytest.mark.parametrize("factory", FACTORIES)
def test_probabilities_valid(factory, league):
    m = factory()
    m.fit(league, _as_of(league))
    f = m.predict("T0", "T9")
    p = np.array([f.p_home, f.p_draw, f.p_away])
    assert (p > 0).all() and abs(p.sum() - 1) < 1e-8


@pytest.mark.parametrize("factory", FACTORIES)
def test_no_leakage_from_future_rows(factory, league):
    as_of = _as_of(league)
    future = league.iloc[[0]].copy()
    future["kickoff_utc"] = as_of + pd.Timedelta(days=2)
    future["home"], future["away"], future["home_goals"], future["away_goals"] = "T9", "T0", 50, 0
    a, b = factory(), factory()
    a.fit(league, as_of)
    b.fit(pd.concat([league, future], ignore_index=True), as_of)
    fa, fb = a.predict("T9", "T0"), b.predict("T9", "T0")
    assert fa.p_home == pytest.approx(fb.p_home, abs=1e-9)


@pytest.mark.parametrize("factory", [EloModel, PoissonModel, DixonColesModel])
def test_strong_beats_weak(factory, league):
    m = factory()
    m.fit(league, _as_of(league))
    assert m.predict("T0", "T9").p_home > 0.6 > m.predict("T9", "T0").p_home


@pytest.mark.parametrize("factory", [EloModel, PoissonModel, DixonColesModel])
def test_promoted_team_reasonable(factory, league):
    m = factory()
    m.fit(league, _as_of(league))
    f = m.predict("Ascendit", "T5")
    assert 0.05 < f.p_home < 0.9 and 0.05 < f.p_away < 0.9
    # un ascendit s'ha de tractar com un equip de la part baixa
    assert f.p_home < m.predict("T0", "T5").p_home


def test_dixon_coles_recovers_parameters(league):
    m = DixonColesModel(half_life_days=10_000)
    m.fit(league, _as_of(league))
    assert m.attack["T0"] > m.attack["T5"] > m.attack["T9"]
    assert 0.1 < m.home_adv < 0.4
    assert m.predict("T0", "T9").grid.shape == (11, 11)


def _with_newcomer(league, results):
    """Afegeix un equip nou amb pocs partits recents (com un ascendit a principi de temporada)."""
    rows = []
    t = league.kickoff_utc.max()
    for k, (rival, gf, ga) in enumerate(results):
        r = league.iloc[0].copy()
        r["fixture_id"], r["home"], r["away"] = f"nou{k}", "Nou", rival
        r["home_goals"], r["away_goals"], r["kickoff_utc"] = gf, ga, t + pd.Timedelta(days=3 * (k + 1))
        rows.append(r)
    return pd.concat([league, pd.DataFrame(rows)], ignore_index=True)


@pytest.mark.parametrize("factory", [PoissonModel, DixonColesModel])
def test_newcomer_with_few_matches_is_shrunk(factory, league):
    # 5 partits: un ascendit que ha marcat moltíssim contra rivals mitjans
    df = _with_newcomer(league, [("T5", 5, 0), ("T6", 4, 0), ("T4", 5, 1), ("T7", 4, 0), ("T3", 4, 1)])
    m = factory()
    m.fit(df, df.kickoff_utc.max() + pd.Timedelta(days=1))
    # amb 5 partits encara no pot ser més fort que el millor equip de la lliga
    assert m.attack["Nou"] < m.attack["T0"]
    assert m.predict("Nou", "T0").p_home < m.predict("T0", "Nou").p_home


def test_xg_weight_uses_expected_goals(league):
    df = league.copy()
    # xG diu que T5 crea molt més del que marca
    df["home_xg"] = np.where(df.home == "T5", df.home_goals + 1.5, df.home_goals)
    df["away_xg"] = np.where(df.away == "T5", df.away_goals + 1.5, df.away_goals)
    as_of = df.kickoff_utc.iloc[-1] + pd.Timedelta(days=1)
    m0, m1 = DixonColesModel(xg_weight=0.0), DixonColesModel(xg_weight=0.7)
    m0.fit(df, as_of)
    m1.fit(df, as_of)
    assert m1.attack["T5"] > m0.attack["T5"] + 0.1


def test_xg_missing_falls_back_to_goals(league):
    df = league.copy()
    df["home_xg"], df["away_xg"] = np.nan, np.nan
    as_of = df.kickoff_utc.iloc[-1] + pd.Timedelta(days=1)
    a, b = DixonColesModel(xg_weight=0.0), DixonColesModel(xg_weight=0.7)
    a.fit(df, as_of)
    b.fit(df, as_of)
    assert a.attack["T0"] == pytest.approx(b.attack["T0"])
