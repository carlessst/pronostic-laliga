"""Alineació confirmada: quanta qualitat habitual es queda fora de l'onze inicial."""
from __future__ import annotations

import pandas as pd

from .availability import _norm


def xi_missing(prof: dict, starters: list[str]) -> tuple[float, float]:
    """(part dels gols+assistències habituals fora de l'onze, defenses titulars habituals fora de l'onze)."""
    xi = {_norm(n) for n in starters}
    xi_last = {n.split()[-1] for n in xi if n}
    att = dfn = 0.0
    for k, (share, starts, is_def, recent) in prof.items():
        if not recent:  # ja no és a l'equip (traspassat o llarga absència): no és una decisió d'aquest onze
            continue
        if k in xi or (k.split() and k.split()[-1] in xi_last and sum(1 for p in prof if p.split()[-1] == k.split()[-1]) == 1):
            continue
        att += share
        if is_def and starts >= 0.5:
            dfn += starts
    return att, dfn


def lineup_features(players: pd.DataFrame, profiles, fixture_ids=None) -> pd.DataFrame:
    """Per a cada partit amb onze conegut: h_att, a_att, h_def, a_def (qualitat que no surt d'inici)."""
    p = players[players.status == "start"]
    if fixture_ids is not None:
        p = p[p.fixture_id.isin(fixture_ids)]
    rows = {}
    for (fid, team), g in p.groupby(["fixture_id", "team"]):
        side = "h" if fid.split("_")[1] == _slug(team) else "a"
        att, dfn = xi_missing(profiles.at(team, pd.Timestamp(g["date"].iloc[0])), list(g["name"]))
        rows.setdefault(fid, {})[f"{side}_att"] = att
        rows[fid][f"{side}_def"] = dfn
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


def _slug(team: str) -> str:
    from .teams import slugify
    return slugify(team)
