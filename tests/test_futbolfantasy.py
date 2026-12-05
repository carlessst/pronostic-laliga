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


def _ff_player(pid, cls, once, x, y, name, slug, prob):
    pos = f' data-onceFF="{once}" data-onceFF-x="{x}" data-onceFF-y="{y}"' if once else ' data-onceFF="suplente"'
    return (f'<div class="jugador_{pid} {cls} camiseta-wrapper" style=""{pos} >'
            f'<a data-probabilidad="{prob}%" href="#"></a>'
            f'<a class="juggador pos-0" href="https://www.futbolfantasy.com/jugadores/{slug}/laliga-26-27">'
            f'<span class="truncate-name mx-auto">{name}</span></a></div>')


def _ff_page():
    out = []
    for n, side in enumerate(("local", "visitante")):
        out.append(f'<div class="relative multi-views campo-wrapper zoom-fix {side} liga ">')
        for k in range(10):
            out.append(_ff_player(f"{n}0{k}", "campo", "titular", f"{10 + 8 * k}%", f"{20 + 5 * k}%", f"Jug {side} {k}", f"jug-{side}-{k}", 80))
        out.append(_ff_player(f"{n}99", "portero", "titular", "50%", "87%", f"Porter {side}", f"porter-{side}", 95))
    for n, side in enumerate(("local", "visitante")):
        out.append('<div class="relative campo-wrapper multi-views suplentes w-100 liga ">')
        out.append(_ff_player(f"{n}77", "campo supl-44", None, "", "", f"Suplent {side}", f"suplent-{side}", 30))
    return "".join(out)


def test_parse_ff_probable_lineup():
    from predictor.ingest.futbolfantasy import parse_lineup, line_of
    lu = parse_lineup(_ff_page())
    home = lu["home"]
    assert sum(p["starter"] for p in home) == 11 and len(home) == 12
    gk = [p for p in home if p["gk"]][0]
    assert gk["name"] == "Porter local" and gk["p_start"] == 0.95 and gk["y"] == 87
    sub = [p for p in lu["away"] if not p["starter"]][0]
    assert sub["name"] == "Suplent visitante" and sub["p_start"] == 0.3 and sub["x"] is None
    assert line_of(11, 66) == "LE" and line_of(50, 70) == "DFC" and line_of(50, 18) == "DEL" and line_of(50, 87, True) == "POR"


def test_parse_ff_without_lineup_returns_none():
    from predictor.ingest.futbolfantasy import parse_lineup
    assert parse_lineup("<html>previa sense onzes</html>") is None
