"""Lesionats i sancionats de LaLiga publicats per FútbolFantasy (el seu robots.txt permet l'accés).
Dues peticions per execució, amb el User-Agent del projecte."""
from __future__ import annotations

import html
import re
import urllib.request

from ..teams import UnknownTeamError, canonical_team

INDEX = "https://www.futbolfantasy.com/laliga/posibles-alineaciones"
BASE = "https://www.futbolfantasy.com"
URLS = {"lesionado": "https://www.futbolfantasy.com/laliga/lesionados",
        "sancionado": "https://www.futbolfantasy.com/laliga/sancionados"}
UA = "pronostic-laliga/0.1 (https://github.com/carlessst/pronostic-laliga; ús personal)"


def http_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode("utf-8", "replace")


def _txt(rx: str, s: str) -> str | None:
    m = re.search(rx, s, re.S)
    return html.unescape(re.sub(r"\s+", " ", m.group(1))).strip() if m else None


def parse(page: str, kind: str, unknown: list[str] | None = None) -> list[dict]:
    out = []
    for sec in page.split('<section class="mod ')[1:]:
        team_name = _txt(r'v3-widget-header__label"><a[^>]*>([^<]+)</a>', sec)
        if not team_name:
            continue
        try:
            team = canonical_team(team_name)
        except UnknownTeamError:
            if unknown is not None:
                unknown.append(team_name)
            continue
        for el in sec.split('class="elemento ')[1:]:
            if not el.startswith(kind):
                continue
            name = _txt(r'class="jugador">([^<]+)<', el)
            if not name:
                continue
            prob = _txt(r'class="prob-\d+[^"]*">(\d+)%', el)
            out.append({"team": team, "player": name, "kind": "lesió" if kind == "lesionado" else "sanció",
                        "detail": _txt(r'class="(?:lesion|sancion)">([^<]+)<', el),
                        "status": _txt(r'rounded-card__status[^"]*">([^<]+)<', el),
                        "p_play": int(prob) / 100 if prob is not None else 0.0})
    return out


def fetch_absences(fetch=http_text, unknown: list[str] | None = None) -> list[dict]:
    """`unknown` recull els noms d'equip que no s'han pogut identificar (perquè no es perdin en silenci)."""
    rows = []
    for kind, url in URLS.items():
        rows += parse(fetch(url), kind, unknown)
    return rows


def _teams_from_slug(slug: str) -> tuple[str, str] | None:
    """«rayo-levante» -> (Rayo Vallecano, Levante); prova cada punt de tall entre els dos equips."""
    parts = slug.split("-")
    for i in range(1, len(parts)):
        try:
            return canonical_team(" ".join(parts[:i])), canonical_team(" ".join(parts[i:]))
        except UnknownTeamError:
            continue
    return None


def match_links(index_html: str, wanted: dict[tuple[str, str], str]) -> dict[str, str]:
    """Enllaços /partidos/ de l'índex que corresponen a partits nostres: fixture_id -> URL."""
    out = {}
    for path, slug in re.findall(r'href="(?:https://www\.futbolfantasy\.com)?(/partidos/\d+-([a-z0-9-]+))"', index_html):
        pair = _teams_from_slug(slug)
        if pair in wanted and wanted[pair] not in out:
            out[wanted[pair]] = BASE + path
    return out


def fetch_match_pages(wanted: dict[tuple[str, str], str], fetch=http_text, pause: float = 2.0) -> dict[str, str]:
    """HTML de la previa de FútbolFantasy de cada partit (una petició per partit, amb pausa entre peticions)."""
    import time
    links = match_links(fetch(INDEX), wanted)
    pages = {}
    for fid, url in links.items():
        time.sleep(pause)
        try:
            pages[fid] = fetch(url)
        except Exception:  # noqa: BLE001 - si una previa falla, la resta continua
            continue
    return pages


_WRAP = re.compile(r'<div\s+class="jugador_(\d+)\s+(campo|portero)\b[^"]*camiseta-wrapper"([^>]*)>')
_REGION = re.compile(r'class="[^"]*\bcampo-wrapper\b([^"]*)"')


def _pct(v: str | None) -> float | None:
    if not v:
        return None
    m = re.match(r"\s*(\d+(?:[.,]\d+)?)\s*(%|px)?", v)
    return float(m.group(1).replace(",", ".")) if m else None


def parse_lineup(page: str) -> dict | None:
    """Onze probable de la previa d'un partit de FútbolFantasy.

    Torna {"home": {...}, "away": {...}} amb, per a cada equip, la llista de jugadors:
    nom, identificador i enllaç de FútbolFantasy, probabilitat de ser titular (0-1), si és de l'onze
    i, per als titulars, la posició al camp (x d'esquerra a dreta i y de l'atac a la porteria, en %).
    """
    regions = []  # (posició, costat): camp local, camp visitant, suplents local, suplents visitant
    supl = 0
    for m in _REGION.finditer(page):
        cls = m.group(1)
        if "suplentes" in cls:
            regions.append((m.start(), ("home", "away")[min(supl, 1)], False))
            supl += 1
        elif re.search(r"\blocal\b", cls):
            regions.append((m.start(), "home", True))
        elif re.search(r"\bvisitante\b", cls):
            regions.append((m.start(), "away", True))
    if not regions:
        return None
    wraps = list(_WRAP.finditer(page))
    out = {"home": [], "away": []}
    seen = set()
    for k, m in enumerate(wraps):
        reg = [r for r in regions if r[0] < m.start()]
        if not reg:
            continue
        _, side, pitch = reg[-1]
        attrs = m.group(3)
        end = wraps[k + 1].start() if k + 1 < len(wraps) else m.end() + 60000
        blk = page[m.end():end]
        name = _txt(r'truncate-name[^"]*">\s*([^<]+?)\s*<', blk)
        if not name or (side, m.group(1)) in seen:
            continue
        seen.add((side, m.group(1)))
        once = _txt(r'data-onceFF="([^"]*)"', attrs) or ""
        slug = _txt(r'href="https://www\.futbolfantasy\.com/jugadores/([^/"]+)', blk)
        prob = _pct(_txt(r'data-probabilidad="([^"]*)"', blk))
        starter = pitch and once == "titular"
        out[side].append({"ff_id": m.group(1), "name": name, "slug": slug,
                          "p_start": prob / 100 if prob is not None else None, "starter": starter,
                          "x": _pct(_txt(r'data-onceFF-x="([^"]*)"', attrs)) if starter else None,
                          "y": _pct(_txt(r'data-onceFF-y="([^"]*)"', attrs)) if starter else None,
                          "gk": m.group(2) == "portero"})
    ok = all(sum(p["starter"] for p in out[s]) == 11 for s in ("home", "away"))
    return out if ok else None


def line_of(x: float, y: float, gk: bool = False) -> str:
    """Codi de posició a partir de la posició al camp de FútbolFantasy."""
    if gk or y >= 80:
        return "POR"
    if y >= 58:
        return "LE" if x <= 20 else "LD" if x >= 80 else "DFC"
    if y >= 40:
        return "ME" if x <= 15 else "MD" if x >= 85 else "MC"
    if y >= 25:
        return "EE" if x <= 25 else "ED" if x >= 75 else "MP"
    return "DEL"


def formation_of(players: list[dict]) -> str | None:
    """Formació (4-2-3-1...) a partir de les alçades dels titulars."""
    ys = [p["y"] for p in players if p["starter"] and p.get("y") is not None and not p.get("gk") and p["y"] < 80]
    if len(ys) != 10:
        return None
    bands = [sum(58 <= y < 80 for y in ys), sum(40 <= y < 58 for y in ys), sum(25 <= y < 40 for y in ys), sum(y < 25 for y in ys)]
    return "-".join(str(b) for b in bands if b)
