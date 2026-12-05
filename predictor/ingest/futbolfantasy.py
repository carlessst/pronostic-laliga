"""Lesionats i sancionats de LaLiga publicats per FútbolFantasy (el seu robots.txt permet l'accés).
Dues peticions per execució, amb el User-Agent del projecte."""
from __future__ import annotations

import html
import re
import urllib.request

from ..teams import UnknownTeamError, canonical_team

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
