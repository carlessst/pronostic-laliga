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
