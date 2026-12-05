import json

import pandas as pd

from predictor.track import track_record


def _write(pred_dir, fid, gen, ko, p):
    d = pred_dir / fid
    d.mkdir(parents=True, exist_ok=True)
    doc = {"fixture_id": fid, "generated_at": gen, "kickoff_utc": ko,
           "markets": {"p_home": p[0], "p_draw": p[1], "p_away": p[2]}}
    (d / f"{gen[:19].replace(':', '').replace('-', '')}.json").write_text(json.dumps(doc))


def test_track_record_counts_hits_and_buckets(tmp_path):
    pred = tmp_path / "predictions"
    rows = []
    specs = [  # (prob, resultat): favorit local en tots
        ((0.65, 0.20, 0.15), (2, 0)), ((0.65, 0.20, 0.15), (0, 1)), ((0.45, 0.30, 0.25), (1, 1)),
        ((0.45, 0.30, 0.25), (3, 1)),
    ]
    for k, (p, (hg, ag)) in enumerate(specs):
        fid, ko = f"S_m{k}", f"2026-10-0{k + 1}T19:00:00+00:00"
        _write(pred, fid, f"2026-09-2{k}T06:00:00+00:00", ko, p)
        rows.append(dict(fixture_id=fid, kickoff_utc=ko, home="A", away="B", home_goals=hg, away_goals=ag,
                         status="played", season="S"))
    # partit amb predicció feta DESPRÉS de començar: no compta
    _write(pred, "S_late", "2026-10-09T20:00:00+00:00", "2026-10-09T19:00:00+00:00", (0.5, 0.3, 0.2))
    rows.append(dict(fixture_id="S_late", kickoff_utc="2026-10-09T19:00:00+00:00", home="A", away="B",
                     home_goals=1, away_goals=0, status="played", season="S"))
    m = pd.DataFrame(rows)
    m["kickoff_utc"] = pd.to_datetime(m.kickoff_utc, utc=True)
    t = track_record(m, pred, pd.Timestamp("2026-11-01", tz="UTC"))
    assert t["n"] == 4 and t["hits"] == 2 and t["misses"] == 2
    assert abs(t["hit_rate"] - 0.5) < 1e-12
    assert abs(t["mean_fav_prob"] - 0.55) < 1e-12
    b = {x["label"]: x for x in t["buckets"]}
    assert b["60–70 %"]["n"] == 2 and b["60–70 %"]["hits"] == 1
    assert b["40–50 %"]["n"] == 2 and b["40–50 %"]["hits"] == 1
    assert [r["hit"] for r in t["rows"]] == [True, False, False, True]  # més recent primer
    assert t["metrics"]["n"] == 4


def test_track_record_empty(tmp_path):
    m = pd.DataFrame(columns=["fixture_id", "kickoff_utc", "home", "away", "home_goals", "away_goals",
                              "status", "season"])
    m["kickoff_utc"] = pd.to_datetime(m.kickoff_utc, utc=True)
    assert track_record(m, tmp_path, pd.Timestamp("2026-11-01", tz="UTC"))["n"] == 0


def test_market_hits(tmp_path):
    pred = tmp_path / "predictions"
    fid, ko = "S_x", "2026-10-01T19:00:00+00:00"
    d = pred / fid
    d.mkdir(parents=True)
    (d / "a.json").write_text(json.dumps({"fixture_id": fid, "generated_at": "2026-09-29T06:00:00+00:00", "kickoff_utc": ko,
        "markets": {"p_home": 0.5, "p_draw": 0.3, "p_away": 0.2, "btts": 0.6, "over_2.5": 0.4, "over_1.5": 0.7,
                    "over_3.5": 0.2, "p_1x": 0.8, "p_x2": 0.5, "p_12": 0.7,
                    "top_scores": [{"score": "2-1", "p": 0.1}]}}))
    m = pd.DataFrame([dict(fixture_id=fid, kickoff_utc=ko, home="A", away="B", home_goals=2, away_goals=1,
                           status="played", season="S")])
    m["kickoff_utc"] = pd.to_datetime(m.kickoff_utc, utc=True)
    t = track_record(m, pred, pd.Timestamp("2026-11-01", tz="UTC"))
    mk = {x["key"]: x for x in t["markets"]}
    assert mk["btts"]["hits"] == 1          # deia sí (60 %) i van marcar tots dos
    assert mk["over_2.5"]["hits"] == 0      # deia menys (40 %) però hi va haver 3 gols -> error
    assert mk["exact"]["hits"] == 1         # marcador més probable 2-1
    row = t["rows"][0]
    assert row["btts_hit"] is True and row["o25_hit"] is False


def test_expected_hits_exact_margin():
    import numpy as np
    from predictor.track import _expected
    # 2 partits amb un 67 % cadascun: 0 encerts passa un 11 % de les vegades -> dins del normal
    assert _expected(np.array([0.67, 0.67]), 0)["verdict"] == "dins"
    # 100 partits al 70 %: 50 encerts és massa poc
    r = _expected(np.full(100, 0.7), 50)
    assert r["verdict"] == "sota" and abs(r["exp_rate"] - 0.7) < 1e-12 and r["lo_rate"] < 0.7 < r["hi_rate"]
    assert _expected(np.full(100, 0.7), 71)["verdict"] == "dins"
