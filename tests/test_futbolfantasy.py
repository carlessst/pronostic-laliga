from predictor.ingest.futbolfantasy import fetch_absences, parse

LES = '''<section class="mod lesionados col-12"><header class="title"><span class="v3-widget-header__label"><a href="x">Barcelona</a></span></header>
<div class="elemento lesionado col-12"><span class="probabilidad-widget"><span class="prob-0 prob-0">0%</span></span>
<a href="j" class="jugador">Lamine Yamal</a><div class="comentario"><span class="lesion">Lesión en el bíceps femoral</span>
<span class="rounded-card__status gravedad-0">Baja hasta finales de diciembre</span></div></div>
<div class="elemento lesionado col-12"><span class="prob-60 prob-60">60%</span><a class="jugador">Pedri</a>
<span class="lesion">Molestias</span></div></section>
<section class="mod lesionados"><header><span class="v3-widget-header__label"><a>Equip Raro</a></span></header>
<div class="elemento lesionado"><a class="jugador">Ningú</a></div></section>'''
SAN = '''<section class="mod sancionados"><header><span class="v3-widget-header__label"><a href="e">Elche</a></span></header>
<div class="elemento sancionado col-12"><a class="jugador">Facundo Buonanotte</a><span class="sancion"> Sanción disciplinaria (2/3) </span></div></section>'''


def test_parse_injuries_and_suspensions():
    rows = fetch_absences(lambda url: LES if "lesionados" in url else SAN)
    assert rows[0] == {"team": "FC Barcelona", "player": "Lamine Yamal", "kind": "lesió",
                       "detail": "Lesión en el bíceps femoral", "status": "Baja hasta finales de diciembre", "p_play": 0.0}
    assert rows[1]["p_play"] == 0.6
    assert rows[2]["team"] == "Elche" and rows[2]["kind"] == "sanció" and rows[2]["detail"] == "Sanción disciplinaria (2/3)"
    assert len(rows) == 3  # l'equip desconegut s'ignora


def test_short_team_names_and_unknown_are_reported():
    page = ('<section class="mod lesionados"><header><span class="v3-widget-header__label"><a>Racing</a></span></header>'
            '<div class="elemento lesionado"><a class="jugador">Íñigo Vicente</a></div></section>'
            '<section class="mod lesionados"><header><span class="v3-widget-header__label"><a>Equip Nou</a></span></header>'
            '<div class="elemento lesionado"><a class="jugador">X</a></div></section>')
    unknown = []
    rows = parse(page, "lesionado", unknown)
    assert rows[0]["team"] == "Racing de Santander" and unknown == ["Equip Nou"]
    for short in ("Athletic", "Atlético", "Rayo"):
        from predictor.teams import canonical_team
        assert canonical_team(short)


def test_match_links_only_for_our_fixtures():
    from predictor.ingest.futbolfantasy import match_links
    html = ('<a href="https://www.futbolfantasy.com/partidos/22596-rayo-levante">x</a>'
            '<a href="/partidos/22599-villarreal-real-sociedad">y</a>'
            '<a href="/partidos/24481-europa-rayo">copa</a>'
            '<a href="/partidos/22980-chelsea-liverpool">premier</a>')
    wanted = {("Rayo Vallecano", "Levante"): "S_rayo_levante", ("Villarreal", "Real Sociedad"): "S_vil_rso"}
    assert match_links(html, wanted) == {
        "S_rayo_levante": "https://www.futbolfantasy.com/partidos/22596-rayo-levante",
        "S_vil_rso": "https://www.futbolfantasy.com/partidos/22599-villarreal-real-sociedad"}
