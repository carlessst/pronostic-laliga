"""Escuts dels equips: URL públiques de TheSportsDB (no se'n guarda cap còpia al repositori)."""
from __future__ import annotations

import json
import logging
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

import pandas as pd

from .teams import UnknownTeamError, canonical_team

log = logging.getLogger(__name__)
API = "https://www.thesportsdb.com/api/v1/json/3/searchteams.php?t={q}"
RETRY_DAYS = 7

# Nom de cerca a TheSportsDB quan no coincideix amb el nom canònic
SEARCH_NAMES = {
    "Athletic Club": "Athletic Bilbao", "Atlético de Madrid": "Atletico Madrid", "FC Barcelona": "Barcelona",
    "Celta": "Celta Vigo", "Alavés": "Alaves", "Deportivo": "Deportivo La Coruna",
    "Racing de Santander": "Racing Santander", "Cádiz": "Cadiz", "Almería": "Almeria", "Leganés": "Leganes",
    "Málaga": "Malaga", "Sporting de Gijón": "Sporting Gijon", "Córdoba": "Cordoba", "Real Oviedo": "Real Oviedo",
}


def http_json(query: str) -> dict:
    url = API.format(q=urllib.parse.quote(query))
    req = urllib.request.Request(url, headers={"User-Agent": "laliga-predictor/0.1 (ús personal)"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    time.sleep(2.1)  # límit de la clau gratuïta: 30 peticions/minut
    return data


def _resolves_to(candidate: dict, team: str) -> bool:
    names = [candidate.get("strTeam") or ""] + (candidate.get("strTeamAlternate") or "").split(",")
    for n in names:
        try:
            if n.strip() and canonical_team(n.strip()) == team:
                return True
        except UnknownTeamError:
            continue
    return False


def _find(team: str, fetch: Callable[[str], dict]) -> str | None:
    for q in dict.fromkeys([SEARCH_NAMES.get(team, team), team]):
        cands = [c for c in (fetch(q).get("teams") or [])
                 if c.get("strSport") == "Soccer" and c.get("strCountry") == "Spain" and c.get("strBadge")]
        for c in cands:
            if _resolves_to(c, team):
                return c["strBadge"]
        if len(cands) == 1:
            return cands[0]["strBadge"]
    return None


def update_crests(teams: list[str], cache_path: Path, fetch: Callable[[str], dict] = http_json) -> dict[str, str]:
    """Retorna equip -> URL de l'escut. Només consulta els equips que no són a la memòria cau
    (o que no es van trobar fa més de RETRY_DAYS dies). Mai falla: sense xarxa, retorna el que hi hagi."""
    cache_path = Path(cache_path)
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    now = pd.Timestamp.now(tz="UTC")
    for team in teams:
        entry = cache.get(team)
        if entry and (entry.get("url") or now - pd.Timestamp(entry["checked"]) < pd.Timedelta(days=RETRY_DAYS)):
            continue
        try:
            cache[team] = {"url": _find(team, fetch), "checked": now.isoformat()}
        except Exception as exc:  # noqa: BLE001 - els escuts són opcionals
            log.warning("Escut de %s no disponible: %s", team, exc)
            break
    if cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1, sort_keys=True))
    return {t: e["url"] for t, e in cache.items() if e.get("url")}


def load_crests(cache_path: Path) -> dict[str, str]:
    cache_path = Path(cache_path)
    if not cache_path.exists():
        return {}
    return {t: e["url"] for t, e in json.loads(cache_path.read_text()).items() if e.get("url")}
