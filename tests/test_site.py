import json
import re

import numpy as np
import pandas as pd
import pytest

from predictor.predict import generate
from predictor.schema import MATCH_COLUMNS, make_fixture_id
from predictor.site.build import build_site


@pytest.fixture
def site(league, tmp_path):
    now = league.kickoff_utc.max() + pd.Timedelta(days=10)
    row = {c: np.nan for c in MATCH_COLUMNS}
    row.update(fixture_id=make_fixture_id("S2", "T0", "T9"), season="S2", kickoff_utc=now + pd.Timedelta(days=2),
               home="T0", away="T9", status="scheduled", source="sim")
    df = pd.concat([league, pd.DataFrame([row])], ignore_index=True)
    data = tmp_path / "data"
    (data / "processed").mkdir(parents=True)
    df.to_csv(data / "processed" / "matches.csv", index=False)
    generate(df, now, out_dir=data / "predictions")
    (data / "processed" / "crests.json").write_text(json.dumps({"T0": {"url": "https://img/t0.png", "checked": "2026-01-01T00:00:00+00:00", "version": "wiki-infobox-1"}}))
    out = tmp_path / "_site"
    build_site(data, out, now)
    return out


def test_all_pages_exist(site):
    for p in ("index.html", "classificacio.html", "rendiment.html", "metodologia.html", "style.css",
              "partit/S2_t0_t9.html", "equip/t0.html"):
        assert (site / p).exists(), p


def test_match_page_has_comma_percentages(site):
    html = (site / "partit" / "S2_t0_t9.html").read_text()
    assert re.search(r"\d+,\d %", html)
    assert "Gols esperats" in html and "<svg" in html


def test_no_forbidden_words_and_lang(site):
    for page in site.rglob("*.html"):
        html = page.read_text()
        assert '<html lang="ca"' in html
        text = re.sub(r"<[^>]+>", " ", html).lower()
        assert not re.search(r"\bsegur\b|\bfix\b|100 %|100 %", text), page


def test_new_pages_exist_and_explain(site):
    how = (site / "com-funciona.html").read_text()
    assert "gols esperats" in how and "Jugar a casa" in how and "Poisson" in how
    assert "T0" in how  # exemple resolt amb un partit real
    track = (site / "encerts.html").read_text()
    assert "Encara no hi ha" in track  # cap partit jugat amb predicció al fixture
    index = (site / "index.html").read_text()
    assert 'href="encerts.html"' in index and 'href="com-funciona.html"' in index


def test_crests_shown_next_to_team_names(site):
    index = (site / "index.html").read_text()
    assert '<img class="crest" src="https://img/t0.png"' in index
    assert 'class="crest crest-none"' in index  # equip sense escut: inicials
    assert 'src="https://img/t0.png"' in (site / "classificacio.html").read_text()


def test_explainer_pages_have_visuals(site):
    how = (site / "com-funciona.html").read_text()
    assert how.count("<svg") >= 4 and "glossari" in how
    perf = (site / "rendiment.html").read_text()
    assert "backtest" in perf.lower() and "sorpresa" in perf
    meth = (site / "metodologia.html").read_text()
    assert "La vida d'una predicció" in meth
