import json

import pandas as pd

from predictor.integrity import check_files, check_matches, run_checks

NOW = pd.Timestamp("2026-12-05T12:00Z")


def _season(season="2026-27", n_teams=20):
    teams = [f"T{i}" for i in range(n_teams)]
    rows = [dict(fixture_id=f"{season}_{h}_{a}", season=season, home=h, away=a, kickoff_utc="2026-09-01T18:00Z",
                 status="played", home_goals=1, away_goals=0, home_shots=10, away_shots=5, home_sot=4, away_sot=2,
                 home_xg=1.2, away_xg=0.4) for h in teams[:2] for a in teams[2:4]]
    df = pd.DataFrame(rows)
    # perquè hi hagi 20 equips
    extra = [dict(fixture_id=f"{season}_{t}_x", season=season, home=t, away=teams[0], kickoff_utc="2026-09-02T18:00Z",
                  status="played", home_goals=0, away_goals=0, home_xg=0.8, away_xg=0.9) for t in teams[4:]]
    return pd.concat([df, pd.DataFrame(extra)], ignore_index=True)


def test_clean_data_has_no_issues():
    assert check_matches(_season(), NOW, "2026-27") == []


def test_detects_duplicates_bad_scores_and_stale_results():
    m = _season()
    m = pd.concat([m, m.iloc[[0]]], ignore_index=True)  # duplicat
    m.loc[1, "home_goals"] = -1
    m.loc[2, ["status", "kickoff_utc"]] = ["scheduled", "2026-12-01T18:00Z"]  # fa 4 dies i sense resultat
    msgs = " | ".join(i["msg"] for i in check_matches(m, NOW, "2026-27"))
    assert "repetits" in msgs and "negatius" in msgs and "sense resultat" in msgs


def test_detects_wrong_number_of_teams_and_matches_in_past_season():
    msgs = " | ".join(i["msg"] for i in check_matches(_season("2025-26", n_teams=19), NOW, "2026-27"))
    assert "19 equips" in msgs and "en lloc de 380" in msgs


def test_detects_stale_injuries_and_missing_predictions(tmp_path):
    (tmp_path / "processed").mkdir()
    (tmp_path / "predictions").mkdir()
    (tmp_path / "processed" / "injuries.json").write_text(json.dumps({"fetched_utc": "2026-12-01T00:00:00+00:00", "rows": []}))
    m = pd.DataFrame([dict(fixture_id="S_a_b", season="2026-27", home="A", away="B", kickoff_utc="2026-12-08T18:00Z",
                           status="scheduled", home_goals=None, away_goals=None)])
    msgs = " | ".join(i["msg"] for i in check_files(tmp_path, NOW, m, "2026-27"))
    assert "no s'actualitzen" in msgs and "sense cap predicció" in msgs


def test_run_checks_writes_report(tmp_path):
    (tmp_path / "processed").mkdir()
    (tmp_path / "predictions").mkdir()
    _season().to_csv(tmp_path / "processed" / "matches.csv", index=False)
    rep = run_checks(tmp_path, NOW, "2026-27")
    assert json.loads((tmp_path / "processed" / "integrity.json").read_text())["n_errors"] == rep["n_errors"]


def test_warns_when_xg_is_late():
    m = _season()
    m.loc[0, ["home_xg", "away_xg", "kickoff_utc"]] = [None, None, "2026-11-20T18:00Z"]
    assert any("sense xG" in i["msg"] for i in check_matches(m, NOW, "2026-27"))
