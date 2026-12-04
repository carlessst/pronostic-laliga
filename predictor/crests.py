"""Escuts dels equips: la imatge de la fitxa (infobox) de l'article de Wikipedia de cada club,
obtinguda amb l'API oficial de MediaWiki. Només es guarda l'adreça (Special:FilePath); la imatge
s'enllaça, no se'n fa cap còpia."""
from __future__ import annotations

import json
import logging
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

import pandas as pd

log = logging.getLogger(__name__)
API = ("https://en.wikipedia.org/w/api.php?action=query&format=json&prop=revisions&rvprop=content"
       "&rvslots=main&redirects=1&titles={titles}")
FILEPATH = "https://en.wikipedia.org/wiki/Special:FilePath/{file}?width=96"
SOURCE_VERSION = "wiki-infobox-1"
_IMAGE = re.compile(r"^\s*\|\s*(?:image|logo)\s*=\s*(.+?)\s*$", re.M | re.I)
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


def infobox_image(wikitext: str) -> str | None:
    """Nom del fitxer del camp `image` (o `logo`) de la fitxa del club."""
    start = wikitext.lower().find("{{infobox")
    if start < 0:
        return None
    m = _IMAGE.search(wikitext, start)
    if not m:
        return None
    v = m.group(1)
    v = re.sub(r"^\[\[\s*(?:File|Image|Fitxer)\s*:", "", v, flags=re.I)
    v = re.sub(r"^(?:File|Image)\s*:", "", v, flags=re.I)
    v = v.split("|")[0].split("]]")[0].split("<!--")[0].strip()
    return v if re.search(r"\.(svg|png|gif|jpe?g)$", v, re.I) else None


def _text(page: dict) -> str:
    rev = (page.get("revisions") or [{}])[0]
    return (rev.get("slots", {}).get("main", {}).get("*") or rev.get("*") or "")


def _resolve(data: dict, titles: list[str]) -> dict[str, str]:
    """Títol demanat -> URL de l'escut, seguint normalitzacions i redireccions."""
    q = data.get("query", {})
    hops = {x["from"]: x["to"] for x in q.get("normalized", []) + q.get("redirects", [])}
    thumbs = {}
    for p in q.get("pages", {}).values():
        f = infobox_image(_text(p))
        if f:
            thumbs[p.get("title")] = FILEPATH.format(file=urllib.parse.quote(f.replace(" ", "_")))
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
    def fresh(e: dict | None) -> bool:
        return bool(e) and e.get("version") == SOURCE_VERSION and (
            bool(e.get("url")) or now - pd.Timestamp(e["checked"]) < pd.Timedelta(days=RETRY_DAYS))

    todo = [t for t in teams if t in WIKI_TITLES and not fresh(cache.get(t))]
    if todo:
        try:
            for i in range(0, len(todo), 5):  # lots petits: el contingut dels articles és gran
                chunk = todo[i:i + 5]
                titles = [WIKI_TITLES[t] for t in chunk]
                found = _resolve(fetch(titles), titles)
                for t in chunk:
                    cache[t] = {"url": found.get(WIKI_TITLES[t]), "checked": now.isoformat(),
                                "version": SOURCE_VERSION}
        except Exception as exc:  # noqa: BLE001 - els escuts són opcionals
            log.warning("Escuts no disponibles: %s", exc)
    if cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1, sort_keys=True))
    return {t: e["url"] for t, e in cache.items() if e.get("url") and e.get("version") == SOURCE_VERSION}


def load_crests(cache_path: Path) -> dict[str, str]:
    cache_path = Path(cache_path)
    if not cache_path.exists():
        return {}
    return {t: e["url"] for t, e in json.loads(cache_path.read_text()).items()
            if e.get("url") and e.get("version") == SOURCE_VERSION}
