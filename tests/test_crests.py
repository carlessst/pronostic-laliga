import json

from predictor.crests import update_crests


def fake_api(calls):
    data = {
        "Barcelona": [{"strTeam": "Barcelona", "strTeamAlternate": "FC Barcelona", "strSport": "Soccer",
                       "strCountry": "Spain", "strBadge": "https://img/barca.png"},
                      {"strTeam": "Barcelona SC", "strTeamAlternate": "", "strSport": "Soccer",
                       "strCountry": "Ecuador", "strBadge": "https://img/bsc.png"}],
        "Athletic Bilbao": [{"strTeam": "Athletic Bilbao", "strTeamAlternate": "Athletic Club", "strSport": "Soccer",
                             "strCountry": "Spain", "strBadge": "https://img/ath.png"}],
    }

    def fetch(query):
        calls.append(query)
        return {"teams": data.get(query)}
    return fetch


def test_update_crests_matches_spanish_team_and_caches(tmp_path):
    calls, cache = [], tmp_path / "crests.json"
    out = update_crests(["FC Barcelona", "Athletic Club", "Desconegut"], cache, fake_api(calls))
    assert out["FC Barcelona"] == "https://img/barca.png"
    assert out["Athletic Club"] == "https://img/ath.png"
    assert out.get("Desconegut") is None
    n = len(calls)
    update_crests(["FC Barcelona", "Athletic Club"], cache, fake_api(calls))
    assert len(calls) == n  # ja eren a la memòria cau
    assert json.loads(cache.read_text())["FC Barcelona"]["url"] == "https://img/barca.png"


def test_update_crests_survives_api_errors(tmp_path):
    def boom(query):
        raise OSError("sense xarxa")
    assert update_crests(["FC Barcelona"], tmp_path / "c.json", boom) == {}
