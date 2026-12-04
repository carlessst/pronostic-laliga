"""Baixes de jugadors importants a partir de les convocatòries.

Definició (igual per a l'històric i per a la temporada actual, perquè el model aprengui
exactament el que veurà en directe):
- importància d'un jugador = fracció dels últims `window` partits de lliga del seu equip
  (mentre era al club) que ha començat de titular;
- baixa = jugador amb importància ≥ `min_imp` que no era a la convocatòria del partit anterior
  (lesionat, sancionat o fora per un altre motiu).
El valor del partit `idx` només fa servir informació fins al partit `idx - 1`.
"""
from __future__ import annotations

import pandas as pd

IN_SQUAD = {"start", "bench"}


def absence_features(long: pd.DataFrame, window: int = 10, min_imp: float = 0.3,
                     suspended: dict | None = None, mode: str = "proxy") -> pd.DataFrame:
    """mode="proxy": baixa = fora de l'última convocatòria (o sancionat per targetes).
    mode="known": baixa = estat «known_out» (lesionat/sancionat/absent) en el mateix partit,
    que és informació pública abans del partit (parts mèdics i sancions)."""
    """`long`: season, team, idx (ordre del partit dins la temporada), player, name, status
    (start | bench | out | left). Retorna una fila per (season, team, idx) per a cada partit i per
    al següent encara no jugat: absent_imp, n_absent, absent_names."""
    out = []
    for (season, team), g in long.groupby(["season", "team"], sort=False):
        idxs = sorted(g.idx.unique())
        st = g.pivot_table(index="player", columns="idx", values="status", aggfunc="first")
        names = g.drop_duplicates("player").set_index("player")["name"]
        for k, idx in enumerate(idxs + [idxs[-1] + 1]):
            prev = idxs[max(0, k - window):k]
            if not prev:
                out.append({"season": season, "team": team, "idx": idx, "absent_imp": 0.0, "n_absent": 0,
                            "absent_names": []})
                continue
            last = prev[-1]
            hist = st[prev]
            at_club = hist.notna() & (hist != "left")
            starts = (hist == "start").sum(axis=1)
            n = at_club.sum(axis=1)
            imp = (starts / n.where(n > 0)).fillna(0.0)
            last_status = st[last]
            if mode == "known":
                cur = st[idx] if idx in st.columns else pd.Series(dtype=object)
                out_last = cur.reindex(imp.index) == "known_out"
            else:
                out_last = last_status.notna() & ~last_status.isin(IN_SQUAD) & (last_status != "left")
            banned = imp.index.isin(list((suspended or {}).get((season, team, idx), ())))
            absent = imp[(imp >= min_imp) & (out_last | banned)]
            out.append({"season": season, "team": team, "idx": idx, "absent_imp": float(absent.sum()),
                        "n_absent": int(len(absent)),
                        "absent_names": [names[p] for p in absent.sort_values(ascending=False).index]})
    return pd.DataFrame(out)


def espn_absences(lineups: pd.DataFrame, matches: pd.DataFrame, season: str, **kw) -> pd.DataFrame:
    """Baixes per partit de la temporada `season` a partir de les convocatòries d'ESPN, amb les
    sancions per targetes (vermella: 1 partit; 5a, 10a i 15a groga: 1 partit)."""
    ko = pd.to_datetime(matches.kickoff_utc, utc=True)
    s = matches[matches.season == season].assign(kickoff_utc=ko[matches.season == season]).sort_values("kickoff_utc")
    rows, susp = [], {}
    lu = lineups[lineups.fixture_id.isin(s.fixture_id)] if len(lineups) else lineups
    for team in sorted(set(s.home) | set(s.away)):
        fx = s[(s.home == team) | (s.away == team)].reset_index(drop=True)
        tl = lu[lu.team == team] if len(lu) else lu
        players = tl.drop_duplicates("player").set_index("player")["name"] if len(tl) else pd.Series(dtype=str)
        yellows: dict[str, int] = {}
        for k, r in fx.iterrows():
            ml = tl[tl.fixture_id == r.fixture_id] if len(tl) else tl
            if not len(ml):
                break  # partit encara no jugat o sense dades: aquí s'acaba l'historial
            st = dict(zip(ml.player, ml.status))
            for p, name in players.items():
                rows.append((season, team, k + 1, p, name, st.get(p, "out")))
            for p, y, red in zip(ml.player, ml.yellow, ml.red):
                yellows[p] = yellows.get(p, 0) + int(y)
                if int(red) or (int(y) and yellows[p] % 5 == 0):
                    susp.setdefault((season, team, k + 2), set()).add(p)
    long = pd.DataFrame(rows, columns=["season", "team", "idx", "player", "name", "status"])
    if not len(long):
        return pd.DataFrame(columns=["fixture_id", "side", "absent_imp", "n_absent", "absent_names"])
    feats = absence_features(long, suspended=susp, **kw)
    out = []
    for team in sorted(set(s.home) | set(s.away)):
        fx = s[(s.home == team) | (s.away == team)].reset_index(drop=True)
        f = feats[feats.team == team].set_index("idx")
        for k, r in fx.iterrows():
            if k + 1 in f.index:
                x = f.loc[k + 1]
                out.append({"fixture_id": r.fixture_id, "side": "home" if r.home == team else "away",
                            "absent_imp": round(float(x.absent_imp), 3), "n_absent": int(x.n_absent),
                            "absent_names": list(x.absent_names)})
    return pd.DataFrame(out)


def _norm(s: str) -> str:
    import unicodedata
    return " ".join(unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower().replace("-", " ").split())


def player_importance(lineups: pd.DataFrame, window: int = 10) -> dict[str, dict[str, float]]:
    """equip -> {nom normalitzat: fracció de titularitats en els últims `window` partits de l'equip}."""
    out: dict[str, dict[str, float]] = {}
    if not len(lineups):
        return out
    for team, g in lineups.groupby("team"):
        last = g.drop_duplicates("fixture_id").sort_values("date").fixture_id.tail(window)
        gg = g[g.fixture_id.isin(last)]
        starts = gg[gg.status == "start"].groupby("name").size() / max(len(last), 1)
        out[team] = {_norm(n): float(v) for n, v in starts.items()}
    return out


def match_importance(name: str, team_imp: dict[str, float]) -> float:
    n = _norm(name)
    if n in team_imp:
        return team_imp[n]
    last = n.split()[-1] if n else ""
    cands = [v for k, v in team_imp.items() if last and (k.split()[-1] == last or n in k or k in n)]
    return cands[0] if len(cands) == 1 else 0.0


def known_absences(injuries: list[dict], lineups: pd.DataFrame, min_imp: float = 0.3) -> dict[str, dict]:
    """equip -> {"absent_imp": suma d'importància × probabilitat de no jugar, "players": [...]}"""
    imp = player_importance(lineups)
    out: dict[str, dict] = {}
    for r in injuries:
        i = match_importance(r["player"], imp.get(r["team"], {}))
        miss = 1.0 - float(r.get("p_play", 0.0))
        d = out.setdefault(r["team"], {"absent_imp": 0.0, "players": []})
        if i >= min_imp and miss >= 0.5:
            d["absent_imp"] += i * miss
        d["players"].append({**r, "importance": round(i, 2)})
    for d in out.values():
        d["players"].sort(key=lambda p: -p["importance"])
    return out
