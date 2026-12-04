import json

from predictor.crests import WIKI_TITLES, update_crests


def fake_api(calls):
    def fetch(titles):
        calls.append(list(titles))
        pages = {}
        for k, t in enumerate(titles):
            if t == "FC_Barcelona":
                pages[str(k)] = {"title": "FC Barcelona", "thumbnail": {"source": "https://upload/barca.png"}}
            elif t == "Athletic_Bilbao":
                pages[str(k)] = {"title": "Athletic Club", "thumbnail": {"source": "https://upload/ath.png"}}
        return {"query": {"normalized": [{"from": "FC_Barcelona", "to": "FC Barcelona"},
                                         {"from": "Athletic_Bilbao", "to": "Athletic Bilbao"}],
                          "redirects": [{"from": "Athletic Bilbao", "to": "Athletic Club"}],
                          "pages": pages}}
    return fetch


def test_update_crests_resolves_redirects_and_caches(tmp_path):
    calls, cache = [], tmp_path / "crests.json"
    out = update_crests(["FC Barcelona", "Athletic Club", "Desconegut"], cache, fake_api(calls))
    assert out == {"FC Barcelona": "https://upload/barca.png", "Athletic Club": "https://upload/ath.png"}
    assert len(calls) == 1  # una sola petició per a tots els equips
    update_crests(["FC Barcelona", "Athletic Club"], cache, fake_api(calls))
    assert len(calls) == 1
    assert json.loads(cache.read_text())["FC Barcelona"]["url"] == "https://upload/barca.png"


def test_every_current_team_has_a_wikipedia_title():
    for team in ["Alavés", "Athletic Club", "Atlético de Madrid", "FC Barcelona", "Celta", "Deportivo", "Elche",
                 "Espanyol", "Getafe", "Levante", "Málaga", "Osasuna", "Racing de Santander", "Rayo Vallecano",
                 "Real Betis", "Real Madrid", "Real Sociedad", "Sevilla", "Valencia", "Villarreal"]:
        assert team in WIKI_TITLES


def test_update_crests_survives_api_errors(tmp_path):
    def boom(titles):
        raise OSError("sense xarxa")
    assert update_crests(["FC Barcelona"], tmp_path / "c.json", boom) == {}
