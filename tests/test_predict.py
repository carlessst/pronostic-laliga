import json

import numpy as np
import pandas as pd

from predictor.predict import closing_prediction, generate, load_versions, official_prediction
from predictor.schema import MATCH_COLUMNS, make_fixture_id


def _with_fixture(league, kickoff, home="T0", away="T9"):
    row = {c: np.nan for c in MATCH_COLUMNS}
    row.update(fixture_id=make_fixture_id("S9", home, away), season="S9", kickoff_utc=kickoff,
               home=home, away=away, status="scheduled", source="sim")
    df = pd.concat([league, pd.DataFrame([row])], ignore_index=True)
    df["kickoff_utc"] = pd.to_datetime(df["kickoff_utc"], utc=True)
    return df


def _now(league):
    return league.kickoff_utc.max() + pd.Timedelta(days=10)


def test_generate_writes_versioned_json(league, tmp_path):
    now = _now(league)
    df = _with_fixture(league, now + pd.Timedelta(days=2))
    paths = generate(df, now, out_dir=tmp_path)
    assert len(paths) == 1
    d = json.loads(paths[0].read_text())
    for k in ("fixture_id", "kickoff_utc", "generated_at", "model_version", "data_version", "markets",
              "lam_home", "lam_away", "grid", "quality"):
        assert k in d
    assert abs(sum(map(sum, d["grid"])) - 1) < 1e-5
    assert d["quality"]["tier"] == "alta"
    f = d["factors"]
    for k in ("mu", "home_adv", "rho", "half_life_days", "attack_home", "defense_home", "attack_away",
              "defense_away", "n_home", "n_away"):
        assert k in f
    import math
    lam = math.exp(f["mu"] + f["home_adv"] + f["attack_home"] + f["defense_away"])
    assert abs(lam - d["lam_home"]) < 1e-9


def test_idempotent_when_nothing_changes(league, tmp_path):
    now = _now(league)
    df = _with_fixture(league, now + pd.Timedelta(days=2))
    generate(df, now, out_dir=tmp_path)
    assert generate(df, now + pd.Timedelta(hours=6), out_dir=tmp_path) == []
    assert len(list(tmp_path.rglob("*.json"))) == 1


def test_postponed_match_keeps_old_version(league, tmp_path):
    now = _now(league)
    p1 = generate(_with_fixture(league, now + pd.Timedelta(days=2)), now, out_dir=tmp_path)[0]
    before = p1.read_text()
    later = now + pd.Timedelta(hours=6)
    p2 = generate(_with_fixture(league, now + pd.Timedelta(days=5)), later, out_dir=tmp_path)
    assert len(p2) == 1 and p1.read_text() == before
    assert len(load_versions(p2[0].parent.name, tmp_path)) == 2


def test_no_prediction_for_started_or_far_matches(league, tmp_path):
    now = _now(league)
    assert generate(_with_fixture(league, now - pd.Timedelta(minutes=1)), now, out_dir=tmp_path) == []
    assert generate(_with_fixture(league, now + pd.Timedelta(days=9)), now, out_dir=tmp_path) == []


def test_official_is_last_before_t_minus_24h(league, tmp_path):
    now = _now(league)
    ko = now + pd.Timedelta(days=3)
    df = _with_fixture(league, ko)
    generate(df, now, out_dir=tmp_path)
    # nova versió a T-6h (dades noves: un partit extra jugat)
    extra = df.iloc[[0]].copy()
    extra["fixture_id"], extra["kickoff_utc"] = "extra", now + pd.Timedelta(days=1)
    df2 = pd.concat([df, extra], ignore_index=True)
    generate(df2, ko - pd.Timedelta(hours=6), out_dir=tmp_path)
    fid = make_fixture_id("S9", "T0", "T9")
    assert len(load_versions(fid, tmp_path)) == 2
    off, clo = official_prediction(fid, ko, tmp_path), closing_prediction(fid, ko, tmp_path)
    assert pd.Timestamp(off["generated_at"]) == now
    assert pd.Timestamp(clo["generated_at"]) == ko - pd.Timedelta(hours=6)


def test_promoted_team_gets_low_quality(league, tmp_path):
    now = _now(league)
    d = json.loads(generate(_with_fixture(league, now + pd.Timedelta(days=1), home="Nou"), now,
                            out_dir=tmp_path)[0].read_text())
    assert d["quality"]["tier"] == "baixa" and d["quality"]["reasons"]
