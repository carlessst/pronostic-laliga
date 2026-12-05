"""Alineació probable calculada per nosaltres a partir de les convocatòries d'ESPN.

Regla, en aquest ordre:
1. Es parteix de l'onze del darrer partit de lliga de l'equip (amb la seva formació i posicions).
2. Cada titular que és baixa (lesió o sanció amb poca probabilitat de jugar) es substitueix pel jugador
   disponible de la mateixa línia (porter, defensa, migcamp, atac) que més ha jugat de titular
   els últims partits, preferint el mateix costat del camp.
3. Si un titular del darrer partit gairebé mai no juga d'inici (rotació puntual) i hi ha un habitual
   disponible de la mateixa línia, es torna a posar l'habitual.

No sap res de decisions tàctiques noves de l'entrenador: és una estimació, no l'onze confirmat.
"""
from __future__ import annotations

import pandas as pd

from .availability import _norm
from .quality import lookup
from .site.charts import _line, _side

RECENT = 5


def _team_rows(df: pd.DataFrame, team: str, before: pd.Timestamp) -> pd.DataFrame:
    g = df[df.team == team].copy()
    if not len(g):
        return g
    g["_d"] = pd.to_datetime(g["date"], utc=True, format="mixed")
    before = pd.Timestamp(before)
    before = before.tz_localize("UTC") if before.tzinfo is None else before.tz_convert("UTC")
    g = g[g._d < before]
    g["player"] = g["player"].astype(str)
    return g.sort_values("_d", kind="stable")


def _num(x) -> str | None:
    if x is None or x != x or str(x).strip() in ("", "nan"):
        return None
    s = str(x)
    return s[:-2] if s.endswith(".0") else s


def season_stats(df: pd.DataFrame, team: str, before: pd.Timestamp, season_prefix: str | None = None) -> dict[str, dict]:
    """jugador -> partits jugats, titularitats, gols, assistències i targetes a la lliga (abans de `before`)."""
    g = _team_rows(df, team, before)
    if season_prefix is not None:
        g = g[g.fixture_id.astype(str).str.startswith(season_prefix)]
    out = {}
    for pid, pg in g.groupby("player", sort=False):
        last = pg.iloc[-1]
        sub = pg["subbed_in"] if "subbed_in" in pg else pd.Series(0, index=pg.index)
        starts = int((pg.status == "start").sum())
        out[pid] = {"id": pid, "name": last["name"], "short": last.get("short") if isinstance(last.get("short"), str) else last["name"],
                    "number": _num(pg["number"].dropna().iloc[-1]) if "number" in pg and pg["number"].notna().any() else None,
                    "starts": starts, "apps": starts + int(pd.to_numeric(sub, errors="coerce").fillna(0).astype(int).sum()),
                    "goals": int(pg.goals.sum()), "assists": int(pg.assists.sum()),
                    "yellow": int(pg.yellow.sum()), "red": int(pg.red.sum())}
    return out


def _usual_line(pg: pd.DataFrame) -> tuple[int | None, int]:
    """Línia i costat habituals d'un jugador segons les posicions on ha sigut titular."""
    st = pg[(pg.status == "start") & (pg.pos.fillna("") != "")]
    if not len(st):
        return None, 1
    pos = st.pos.mode().iloc[0]
    return _line(pos), _side(pos)


def probable_xi(df: pd.DataFrame, team: str, before: pd.Timestamp, absent: list[str]) -> dict | None:
    g = _team_rows(df, team, before)
    if not len(g):
        return None
    fids = list(dict.fromkeys(g.fixture_id))
    last_fid, recent = fids[-1], fids[-RECENT:]
    last = g[g.fixture_id == last_fid]
    gr = g[g.fixture_id.isin(recent)]
    rate = (gr[gr.status == "start"].groupby("player").size() / len(recent)).to_dict()
    pool = gr.drop_duplicates("player", keep="last").set_index("player")
    names = {_norm(str(n)): pid for pid, n in pool["name"].items()}
    missing = {pid for a in absent if (pid := lookup(a, names)) is not None}
    usual = {pid: _usual_line(pg) for pid, pg in g.groupby("player", sort=False)}
    season_starts = g[g.status == "start"].groupby("player").size().to_dict()
    sub_apps = (g[pd.to_numeric(g.get("subbed_in", 0), errors="coerce").fillna(0) > 0].groupby("player").size().to_dict()
                if "subbed_in" in g else {})

    slots = [(r.pos or "", str(r.player)) for r in last[last.status == "start"].itertuples()]
    taken = {pid for _, pid in slots}
    changes = []

    def best(pos: str, min_rate: float = 0.0) -> str | None:
        ln, side = _line(pos), _side(pos)
        cands = []
        for pid in pool.index:
            if pid in taken or pid in missing or rate.get(pid, 0.0) < min_rate:
                continue
            uln, uside = usual.get(pid, (None, 1))
            if ln != 0 and uln == 0:
                continue  # un porter no fa de jugador de camp
            same = uln == ln or (ln in (2, 3) and uln in (2, 3)) or (ln in (4, 5) and uln in (4, 5))
            if ln == 0 and uln != 0:
                continue  # a porteria només hi va un porter
            cands.append((same, uln == ln, uside == side, rate.get(pid, 0.0), season_starts.get(pid, 0),
                          sub_apps.get(pid, 0), pid))
        cands = [c for c in cands if c[0]] or ([] if ln == 0 else cands)
        return max(cands)[-1] if cands else None

    for i, (pos, pid) in enumerate(slots):
        if pid in missing:
            new = best(pos)
            if new:
                slots[i] = (pos, new)
                taken.add(new)
                changes.append({"out": pool.loc[pid, "name"] if pid in pool.index else pid, "in": pool.loc[new, "name"]})
        elif rate.get(pid, 0.0) < 0.4 and len(recent) >= 3:
            new = best(pos, min_rate=0.6)
            if new:
                slots[i] = (pos, new)
                taken.discard(pid); taken.add(new)
                changes.append({"out": pool.loc[pid, "name"], "in": pool.loc[new, "name"], "why": "rotació"})

    formation = last["formation"].dropna().iloc[0] if "formation" in last and last["formation"].notna().any() else None
    players = []
    for pos, pid in slots:
        r = pool.loc[pid] if pid in pool.index else last[last.player == pid].iloc[0]
        players.append({"id": pid, "name": r["name"], "short": r.get("short") if isinstance(r.get("short"), str) else r["name"],
                        "number": _num(r.get("number")), "pos": pos, "starter": True, "rate": float(rate.get(pid, 0.0)),
                        "n_recent": len(recent)})
    return {"formation": formation, "players": players, "changes": changes,
            "based_on": str(last["_d"].iloc[0].date()), "probable": True}


def match_player(name: str, slug: str | None, cands: dict[str, str]) -> str | None:
    """Troba el jugador d'ESPN (nom normalitzat -> id) que correspon a un nom curt de FútbolFantasy.

    Prova, per ordre: el nom tal qual, el nom complet de l'enllaç («isi-palazon»), i finalment
    la semblança de lletres amb cada nom de la plantilla (per a «Brugui» / «Roger Brugué»).
    """
    import difflib
    for q in (name, (slug or "").replace("-", " ")):
        if q and (pid := lookup(q, cands)) is not None:
            return pid
    best, score = None, 0.0
    qs = [_norm(name)] + ([_norm(slug.replace("-", " "))] if slug else [])
    for n, pid in cands.items():
        toks = n.split()
        for q in qs:
            r = max(difflib.SequenceMatcher(None, q, n).ratio(),
                    max((difflib.SequenceMatcher(None, q, t).ratio() for t in toks), default=0.0),
                    max((difflib.SequenceMatcher(None, qt, t).ratio() for qt in q.split() for t in toks if len(qt) > 3 and len(t) > 3), default=0.0))
            if r > score:
                best, score = pid, r
    return best if score >= 0.8 else None
