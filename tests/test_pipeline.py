import json
import shutil
from pathlib import Path

import pandas as pd

from predictor import pipeline

FIX = Path(__file__).parent / "fixtures"


def fake_download(url: str, dest: Path) -> bool:
    if "football-data" in url:
        return False  # font caiguda
    season = url.split("/")[-2]
    src = FIX / "openfootball" / f"es_{season}.json"
    if not src.exists():
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, dest)
    return True


def test_pipeline_survives_football_data_outage(tmp_path):
    now = pd.Timestamp("2026-10-07T06:00Z")
    status = pipeline.run(tmp_path / "data", tmp_path / "_site", now, first_season="2022-23",
                          downloader=fake_download, backtest=False,
                          crest_fetch=lambda q: {"teams": None}, espn_fetch=lambda p: {"events": []}, injuries_fetch=lambda u: "")
    assert status["sources"] == {"football-data": False, "openfootball": True}
    saved = json.loads((tmp_path / "data" / "processed" / "status.json").read_text())
    assert saved["sources"]["football-data"] is False
    assert (tmp_path / "_site" / "index.html").exists()
    assert "Football-Data no ha respost" in (tmp_path / "_site" / "index.html").read_text()
    preds = list((tmp_path / "data" / "predictions").rglob("*.json"))
    assert len(preds) == 10
    # segona execució sense dades noves: cap fitxer nou
    pipeline.run(tmp_path / "data", tmp_path / "_site", now + pd.Timedelta(hours=6), first_season="2022-23",
                 downloader=fake_download, backtest=False, crest_fetch=lambda q: {"teams": None}, espn_fetch=lambda p: {"events": []}, injuries_fetch=lambda u: "")
    assert len(list((tmp_path / "data" / "predictions").rglob("*.json"))) == 10


def test_season_of():
    assert pipeline.season_of(pd.Timestamp("2026-12-04", tz="UTC")) == "2026-27"
    assert pipeline.season_of(pd.Timestamp("2027-05-30", tz="UTC")) == "2026-27"
    assert pipeline.season_of(pd.Timestamp("2027-07-02", tz="UTC")) == "2027-28"


def test_backtest_reruns_when_model_version_changes(tmp_path):
    import json as _j
    from predictor.predict import MODEL_VERSION
    rep = tmp_path / "backtest.json"
    now = pd.Timestamp("2026-12-04T18:00Z")
    rep.write_text(_j.dumps({"generated_at": now.isoformat(), "model_version": "dc-0.9"}))
    assert pipeline._needs_backtest(rep, now)
    rep.write_text(_j.dumps({"generated_at": now.isoformat(), "model_version": MODEL_VERSION}))
    assert not pipeline._needs_backtest(rep, now)
