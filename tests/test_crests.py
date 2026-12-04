import json

from predictor.crests import SOURCE_VERSION, WIKI_TITLES, infobox_image, update_crests

RM = """{{Short description|Spanish football club}}
{{Infobox football club
| clubname = Real Madrid
| image = Real Madrid CF.svg
| upright = 0.8
| fullname = Real Madrid Club de Fútbol
| ground = [[Santiago Bernabéu Stadium]]
}}"""
ATH = """{{Infobox football club
| clubname    = Athletic Club
| image       = [[File:Club Athletic Bilbao logo.svg|180px]]
}}"""
GET = """{{Infobox football club
| clubname = Getafe
| image = Getafe CF Logo.png
| ground = Coliseum
}}
[[File:The Coliseum Alfonso Pérez in 2018.jpg|thumb]]"""


def test_infobox_image_variants():
    assert infobox_image(RM) == "Real Madrid CF.svg"
    assert infobox_image(ATH) == "Club Athletic Bilbao logo.svg"
    assert infobox_image(GET) == "Getafe CF Logo.png"
    assert infobox_image("Sense infobox") is None


def fake_api(calls, pages):
    def fetch(titles):
        calls.append(list(titles))
        return {"query": {
            "normalized": [{"from": t, "to": t.replace("_", " ")} for t in titles],
            "redirects": [{"from": "Athletic Bilbao", "to": "Athletic Club"}],
            "pages": {str(k): {"title": title, "revisions": [{"slots": {"main": {"*": text}}}]}
                      for k, (title, text) in enumerate(pages.items())}}}
    return fetch


def test_update_crests_builds_filepath_urls_and_caches(tmp_path):
    calls, cache = [], tmp_path / "crests.json"
    pages = {"Real Madrid CF": RM, "Athletic Club": ATH}
    out = update_crests(["Real Madrid", "Athletic Club", "Desconegut"], cache, fake_api(calls, pages))
    assert out["Real Madrid"] == "https://en.wikipedia.org/wiki/Special:FilePath/Real_Madrid_CF.svg?width=96"
    assert out["Athletic Club"].endswith("Club_Athletic_Bilbao_logo.svg?width=96")
    update_crests(["Real Madrid", "Athletic Club"], cache, fake_api(calls, pages))
    assert len(calls) == 1
    assert json.loads(cache.read_text())["Real Madrid"]["version"] == SOURCE_VERSION


def test_old_cache_entries_are_refreshed(tmp_path):
    cache = tmp_path / "crests.json"
    cache.write_text(json.dumps({"Real Madrid": {"url": "https://stadium.jpg", "checked": "2026-12-04T00:00:00+00:00"}}))
    out = update_crests(["Real Madrid"], cache, fake_api([], {"Real Madrid CF": RM}))
    assert out["Real Madrid"].endswith("Real_Madrid_CF.svg?width=96")


def test_every_current_team_has_a_wikipedia_title():
    for team in ["Alavés", "Athletic Club", "Atlético de Madrid", "FC Barcelona", "Celta", "Deportivo", "Elche",
                 "Espanyol", "Getafe", "Levante", "Málaga", "Osasuna", "Racing de Santander", "Rayo Vallecano",
                 "Real Betis", "Real Madrid", "Real Sociedad", "Sevilla", "Valencia", "Villarreal"]:
        assert team in WIKI_TITLES


def test_update_crests_survives_api_errors(tmp_path):
    def boom(titles):
        raise OSError("sense xarxa")
    assert update_crests(["FC Barcelona"], tmp_path / "c.json", boom) == {}
