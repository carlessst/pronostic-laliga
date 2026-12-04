"""Escuts dels equips: miniatura de l'article de Wikipedia de cada club, obtinguda amb l'API
oficial de MediaWiki. Només es guarda l'adreça; la imatge s'enllaça, no se'n fa cap còpia."""
from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

import pandas as pd

log = logging.getLogger(__name__)
API = ("https://en.wikipedia.org/w/api.php?action=query&format=json&prop=pageimages&pithumbsize=96"
       "&redirects=1&titles={titles}")
USER_AGENT = "pronostic-laliga/0.1 (https://github.com/carlessst/pronostic-laliga; ús personal)"
RETRY_DAYS = 7

WIKI_TITLES = {
    "Alavés": "Deportivo_Alavés", "Almería": "UD_Almería", "Athletic Club": "Athletic_Bilbao",
    "Atlético de Madrid": "Atlético_Madrid", "Cádiz": "Cádiz_CF", "Celta": "RC_Celta_de_Vigo",
    "Córdoba": "Córdoba_CF", "Deportivo": "Deportivo_de_La_Coruña", "Eibar": "SD_Eibar", "Elche": "Elche_CF",
    "Espanyol": "RCD_Espanyol", "FC Barcelona": "FC_Barcelona", "Getafe": "Getafe_CF", "Gimnàstic": "Gimnàstic_de_Tarragona",
    "Girona": "Girona_FC", "Granada": "Granada_CF", "Hércules": "Hércules_CF", "Huesca": "SD_Huesca",
    "Las Palmas": "UD_Las_Palmas", "Leganés": "CD_Leganés", "Levante": "Levante_UD", "Málaga": "Málaga_CF",
    "Mallorca": "RCD_Mallorca", "Murcia": "Real_Murcia", "Numancia": "CD_Numancia", "Osasuna": "CA_Osasuna",
    "Racing de Santander": "Racing_de_Santander", "Rayo Vallecano": "Rayo_Vallecano", "Real Betis": "Real_Betis",
    "Real Madrid": "Real_Madrid_CF", "Real Oviedo": "Real_Oviedo", "Real Sociedad": "Real_Sociedad",
    "Real Valladolid": "Real_Valladolid", "Real Zaragoza": "Real_Zaragoza", "Recreativo": "Recreativo_de_Huelva",
    "Sevilla": "Sevilla_FC", "Sporting de Gijón": "Sporting_de_Gijón", "Tenerife": "CD_Tenerife",
    "Valencia": "Valencia_CF", "Villarreal": "Villarreal_CF", "Xerez": "Xerez_CD",
}


def http_json(titles: list[str]) -> dict:
    url = API.format(titles=urllib.parse.quote("|".join(titles), safe="|"))
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _resolve(data: dict, titles: list[str]) -> dict[str, str]:
    """Títol demanat -> URL de la miniatura, seguint normalitzacions i redireccions."""
    q = data.get("query", {})
    hops = {x["from"]: x["to"] for x in q.get("normalized", []) + q.get("redirects", [])}
    thumbs = {p.get("title"): p.get("thumbnail", {}).get("source") for p in q.get("pages", {}).values()}
    out = {}
    for t in titles:
        cur, seen = t, set()
        while cur in hops and cur not in seen:
            seen.add(cur)
            cur = hops[cur]
        if thumbs.get(cur):
            out[t] = thumbs[cur]
    return out


def update_crests(teams: list[str], cache_path: Path, fetch: Callable[[list[str]], dict] = http_json) -> dict[str, str]:
    """Retorna equip -> URL de l'escut. Només consulta els que falten (o que no es van trobar fa
    més de RETRY_DAYS dies). Mai falla: sense xarxa, retorna el que ja hi hagi a la memòria cau."""
    cache_path = Path(cache_path)
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    now = pd.Timestamp.now(tz="UTC")
    todo = [t for t in teams if t in WIKI_TITLES and not (
        (e := cache.get(t)) and (e.get("url") or now - pd.Timestamp(e["checked"]) < pd.Timedelta(days=RETRY_DAYS)))]
    if todo:
        try:
            titles = [WIKI_TITLES[t] for t in todo]
            found = _resolve(fetch(titles), titles)
            for t in todo:
                cache[t] = {"url": found.get(WIKI_TITLES[t]), "checked": now.isoformat()}
        except Exception as exc:  # noqa: BLE001 - els escuts són opcionals
            log.warning("Escuts no disponibles: %s", exc)
    if cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1, sort_keys=True))
    return {t: e["url"] for t, e in cache.items() if e.get("url")}


def load_crests(cache_path: Path) -> dict[str, str]:
    cache_path = Path(cache_path)
    if not cache_path.exists():
        return {}
    return {t: e["url"] for t, e in json.loads(cache_path.read_text()).items() if e.get("url")}
