"""Noms canònics d'equip i àlies de cada font."""
from __future__ import annotations

import unicodedata


class UnknownTeamError(KeyError):
    """Nom d'equip que no és a la taula d'àlies."""


# nom canònic -> àlies (openfootball, Football-Data, variants habituals)
_CANON: dict[str, list[str]] = {
    "Alavés": ["CD Alavés", "Deportivo Alavés", "Alaves"],
    "Almería": ["UD Almería", "Almeria"],
    "Athletic Club": ["Ath Bilbao", "Athletic Bilbao", "Athletic"],
    "Atlético de Madrid": ["Club Atlético de Madrid", "Atlético Madrid", "Ath Madrid", "Atletico Madrid", "Atlético", "Atleti"],
    "Cádiz": ["Cádiz CF", "Cadiz"],
    "Celta": ["RC Celta", "RC Celta de Vigo", "Celta Vigo", "Celta de Vigo"],
    "Córdoba": ["Córdoba CF", "Cordoba"],
    "Deportivo": ["Deportivo La Coruña", "RC Deportivo La Coruña", "La Coruna", "Deportivo de La Coruña", "Deportivo de A Coruña"],
    "Eibar": ["SD Eibar"],
    "Elche": ["Elche CF"],
    "Espanyol": ["RCD Espanyol de Barcelona", "RCD Espanyol Barcelona", "Espanyol Barcelona", "Espanol", "RCD Espanyol"],
    "FC Barcelona": ["Barcelona"],
    "Getafe": ["Getafe CF"],
    "Gimnàstic": ["Gimnastic", "Gimnàstic de Tarragona"],
    "Girona": ["Girona FC"],
    "Granada": ["Granada CF"],
    "Hércules": ["Hercules", "Hércules CF"],
    "Huesca": ["SD Huesca"],
    "Las Palmas": ["UD Las Palmas"],
    "Leganés": ["CD Leganés", "Leganes"],
    "Levante": ["Levante UD"],
    "Málaga": ["Málaga CF", "Malaga"],
    "Mallorca": ["RCD Mallorca"],
    "Murcia": ["Real Murcia"],
    "Numancia": ["CD Numancia"],
    "Osasuna": ["CA Osasuna"],
    "Racing de Santander": ["Real Racing Club de Santander", "Santander", "Racing Santander", "Racing"],
    "Rayo Vallecano": ["Rayo Vallecano de Madrid", "Vallecano", "Rayo"],
    "Real Betis": ["Real Betis Balompié", "Betis"],
    "Real Madrid": ["Real Madrid CF"],
    "Real Oviedo": ["Oviedo"],
    "Real Sociedad": ["Real Sociedad de Fútbol", "Sociedad", "R. Sociedad"],
    "Real Valladolid": ["Real Valladolid CF", "Valladolid"],
    "Real Zaragoza": ["Zaragoza"],
    "Recreativo": ["Recreativo de Huelva", "Recreativo Huelva"],
    "Sevilla": ["Sevilla FC"],
    "Sporting de Gijón": ["Sporting Gijón", "Sp Gijon"],
    "Tenerife": ["CD Tenerife"],
    "Valencia": ["Valencia CF"],
    "Villarreal": ["Villarreal CF"],
    "Xerez": ["Xerez CD"],
}


def _key(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return " ".join(s.lower().replace(".", " ").split())


TEAM_ALIASES: dict[str, str] = {}
for _canon, _aliases in _CANON.items():
    for _a in [_canon, *_aliases]:
        TEAM_ALIASES[_key(_a)] = _canon


def canonical_team(name: str) -> str:
    try:
        return TEAM_ALIASES[_key(name)]
    except KeyError:
        raise UnknownTeamError(name) from None


def slugify(name: str) -> str:
    return "-".join(_key(name).replace("'", " ").split())
