"""Importància dels jugadors per qualitat i pes de les baixes en atac i en defensa.

- Atac: fracció dels gols i assistències de l'equip (últims 20 partits) que aporta el jugador.
- Defensa: per a porters i defenses, fracció dels últims 20 partits que han estat titulars.
Una baixa compta multiplicada per la probabilitat que no jugui."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .availability import _norm

DEF_POS = {"G", "GK", "CD", "CD-L", "CD-R", "CB", "CB-L", "CB-R", "LB", "RB", "LWB", "RWB", "D", "SW", "LCB", "RCB"}


class Profiles:
    def __init__(self, players: pd.DataFrame, window: int = 20):
        p = players.copy()
        p["date"] = pd.to_datetime(p["date"], utc=True, format="mixed").dt.tz_convert(None)
        for c in ("goals", "assists"):
            if c not in p:
                p[c] = 0
        if "pos" not in p:
            p["pos"] = ""
        p["key"] = p["name"].astype(str).map(_norm)
        p["ga"] = p["goals"].fillna(0) + p["assists"].fillna(0)
        pos = p[~p["pos"].isin(["SUB", "", None]) & p["pos"].notna()]
        self.pos = pos.groupby(["team", "key"])["pos"].agg(lambda s: s.mode().iat[0]).to_dict()
        self.window = window
        self.by_team = {t: g.sort_values("date") for t, g in p.groupby("team")}
        self.dates = {t: np.sort(g.drop_duplicates("fixture_id")["date"].to_numpy()) for t, g in self.by_team.items()}

    def at(self, team: str, when: pd.Timestamp, lookback: int = 60) -> dict[str, tuple[float, float, bool, bool]]:
        """nom normalitzat -> (part de G+A, fracció de titularitats, és defensa, és a l'equip ara) abans de `when`.

        La importància de cada jugador es calcula amb els seus últims `window` partits DISPONIBLE (convocat),
        no amb els últims partits de l'equip: així un jugador que fa deu jornades que està lesionat continua
        comptant com el titular que era abans de lesionar-se."""
        g = self.by_team.get(team)
        if g is None:
            return {}
        when = pd.Timestamp(when)
        when = when.tz_convert(None) if when.tzinfo else when
        ds = self.dates[team]
        prev = ds[ds < np.datetime64(when)]
        if not len(prev):
            return {}
        start = pd.Timestamp(prev[max(0, len(prev) - lookback)])
        w = g[(g["date"] >= start) & (g["date"] < when)]
        team_ga = w.groupby("fixture_id")["ga"].sum()
        last5 = set(pd.Series(prev[-5:]).map(pd.Timestamp))
        recent = set(w[w["date"].isin(last5)]["key"])
        out = {}
        for k, pg in w.groupby("key", sort=False):
            mine = pg.drop_duplicates("fixture_id").tail(self.window)  # últims partits en què estava convocat
            fids = mine["fixture_id"]
            ga_team = max(float(team_ga.reindex(fids).sum()), 1.0)
            out[k] = (float(mine["ga"].sum()) / ga_team, float((mine["status"] == "start").mean()),
                      self.pos.get((team, k), "") in DEF_POS, k in recent)
        return out


def lookup(name: str, prof: dict) -> tuple | None:
    n = _norm(name)
    if n in prof:
        return prof[n]
    last = n.split()[-1] if n else ""
    c = [k for k in prof if last and (k.split()[-1] == last or n in k or k in n)]
    return prof[c[0]] if len(c) == 1 else None


def team_absence(prof: dict, absent: list[tuple[str, float]]) -> tuple[float, float, list[dict]]:
    att = dfn = 0.0
    detail = []
    for name, miss in absent:
        q = lookup(name, prof)
        share, starts, is_def = q[:3] if q else (0.0, 0.0, False)
        att += share * miss
        if is_def:
            dfn += starts * miss
        detail.append({"name": name, "ga_share": round(share, 3), "starts": round(starts, 2), "defender": bool(is_def)})
    return att, dfn, detail
