"""Format en català."""
from __future__ import annotations

import pandas as pd

TZ = "Europe/Madrid"
DIES = ["dilluns", "dimarts", "dimecres", "dijous", "divendres", "dissabte", "diumenge"]
MESOS = ["gener", "febrer", "març", "abril", "maig", "juny", "juliol", "agost", "setembre", "octubre",
         "novembre", "desembre"]


def pct(p, decimals: int = 1) -> str:
    if p is None or p != p:
        return "–"
    return f"{p * 100:.{decimals}f}".replace(".", ",") + " %"


def num(x, decimals: int = 2) -> str:
    if x is None or x != x:
        return "–"
    return f"{x:.{decimals}f}".replace(".", ",")


def local(ts) -> pd.Timestamp:
    return pd.Timestamp(ts).tz_convert(TZ)


def _de(mes: str) -> str:
    return f"d'{mes}" if mes[0] in "aeiou" else f"de {mes}"


def day(ts) -> str:
    t = local(ts)
    return f"{DIES[t.weekday()]} {t.day} {_de(MESOS[t.month - 1])}"


def ddmm(ts) -> str:
    """Data curta: «23/11»."""
    t = local(ts)
    return f"{t.day:02d}/{t.month:02d}"


def hour(ts) -> str:
    return local(ts).strftime("%H:%M")


def datetime_ca(ts) -> str:
    t = local(ts)
    return f"{t.day} {_de(MESOS[t.month - 1])} de {t.year}, {t.strftime('%H:%M')}"


def de(name: str) -> str:
    """Preposició «de» amb apostrofació: «d'Espanyol», «de Getafe»."""
    import unicodedata
    first = unicodedata.normalize("NFKD", name)[:2].lower()
    vowel = first[:1] in "aeiou" or (first[:1] == "h" and first[1:2] in "aeiou")
    return f"d'{name}" if vowel else f"de {name}"


def prob(p) -> str:
    """Probabilitat per a taules: evita «0,0 %» i «100,0 %» quan no són exactes."""
    if p is None or p != p:
        return "–"
    if p == 0:
        return "–"
    if p < 0.001:
        return "<0,1\u00a0%"
    if p > 0.999:
        return ">99,9\u00a0%"
    return pct(p)
