"""Perfil estadístic de cada equip per a la prèvia: mitjanes per partit de la temporada, rànquing a la lliga
i el mateix només a casa o només a fora. Dades: Football-Data (gols, xG, xuts, faltes, córners, targetes)
i ESPN (possessió, passades, entrades, intercepcions...)."""
from __future__ import annotations

import numpy as np
import pandas as pd

# clau, etiqueta, grup, millor (+1 més és millor, -1 menys és millor, 0 neutre), decimals, sufix
METRICS = [
    ("pts", "Punts per partit", "Resultats", 1, 2, ""),
    ("xgd", "Diferència d'xG (a favor − en contra)", "Resultats", 1, 2, ""),
    ("gf", "Gols marcats", "Atac", 1, 2, ""),
    ("xgf", "Gols esperats (xG) a favor", "Atac", 1, 2, ""),
    ("shots", "Xuts", "Atac", 1, 1, ""),
    ("sot", "Xuts a porteria", "Atac", 1, 1, ""),
    ("shot_acc", "Xuts a porteria (%)", "Atac", 1, 0, " %"),
    ("conv", "Gols per cada 10 xuts", "Atac", 1, 1, ""),
    ("corners", "Córners a favor", "Atac", 1, 1, ""),
    ("corners_a", "Córners en contra", "Defensa", -1, 1, ""),
    ("ht_gf", "Gols a la primera part", "Atac", 1, 2, ""),
    ("ga", "Gols encaixats", "Defensa", -1, 2, ""),
    ("xga", "Gols esperats (xG) en contra", "Defensa", -1, 2, ""),
    ("shots_a", "Xuts rebuts", "Defensa", -1, 1, ""),
    ("sot_a", "Xuts a porteria rebuts", "Defensa", -1, 1, ""),
    ("cs", "Porteria a zero (%)", "Defensa", 1, 0, " %"),
    ("saves", "Aturades del porter", "Defensa", 0, 1, ""),
    ("tilt", "Tilt APROXIMAT (xuts + córners, %)", "Joc", 1, 1, " %"),
    ("possessionPct", "Possessió (%)", "Joc", 0, 1, " %"),
    ("totalPasses", "Passades", "Joc", 0, 0, ""),
    ("passPct", "Encert en la passada (%)", "Joc", 1, 0, " %"),
    ("totalLongBalls", "Passades llargues", "Joc", 0, 1, ""),
    ("totalCrosses", "Centrades", "Joc", 0, 1, ""),
    ("totalTackles", "Entrades", "Joc", 0, 1, ""),
    ("interceptions", "Intercepcions", "Joc", 0, 1, ""),
    ("totalClearance", "Rebutjades", "Joc", 0, 1, ""),
    ("offsides", "Fores de joc", "Joc", 0, 1, ""),
    ("fouls", "Faltes comeses", "Disciplina", -1, 1, ""),
    ("yellow", "Targetes grogues", "Disciplina", -1, 2, ""),
    ("red", "Targetes vermelles", "Disciplina", -1, 2, ""),
    ("xg_per_shot", "xG per xut a favor (qualitat de les ocasions)", "Derivades", 1, 3, ""),
    ("xga_per_shot", "xG per xut rebut (qualitat de les ocasions rivals)", "Derivades", -1, 3, ""),
    ("finishing", "Gols per sobre de l'xG (finalització)", "Derivades", 1, 2, ""),
    ("prevented", "Gols evitats respecte a l'xG en contra", "Derivades", 1, 2, ""),
    ("save_pct", "Aturades (% dels xuts a porteria rebuts)", "Derivades", 1, 0, " %"),
    ("shot_share", "% dels xuts del partit", "Derivades", 1, 1, " %"),
    ("xg_share", "% de l'xG del partit", "Derivades", 1, 1, " %"),
    ("ppda", "PPDA APROXIMAT (passades rivals per acció defensiva)", "Derivades", -1, 1, ""),
    ("shots_per_goal", "Xuts per gol", "Derivades", -1, 1, ""),
    ("fouls_per_card", "Faltes per targeta groga", "Derivades", 0, 1, ""),
    ("btts", "Partits on marquen tots dos (%)", "Tendències", 0, 0, " %"),
    ("over25", "Partits amb més de 2,5 gols (%)", "Tendències", 0, 0, " %"),
]
PCT_FROM_FRACTION = {"passPct"}  # ESPN dona aquests en fracció (0,83)
ESPN_STATS = ["possessionPct", "totalPasses", "passPct", "totalLongBalls", "totalCrosses", "totalTackles",
              "interceptions", "totalClearance", "offsides", "saves", "foulsCommitted"]
DERIVED = {"shot_acc", "conv", "xgd", "xg_per_shot", "xga_per_shot", "finishing", "prevented", "save_pct",
           "shot_share", "xg_share", "ppda", "shots_per_goal", "fouls_per_card"}


def _tilt(sh, co, sh_o, co_o) -> float:
    """Tilt aproximat: part de les accions d'atac (xuts + córners) del partit que són de l'equip, en %.
    El field tilt «de veritat» fa servir tocs o passades a l'últim terç, que les fonts gratuïtes no tenen."""
    vals = [sh, co, sh_o, co_o]
    if any(v is None or v != v for v in vals):
        return np.nan
    tot = sh + co + sh_o + co_o
    return float(100 * (sh + co) / tot) if tot else 50.0


def long_table(m: pd.DataFrame, espn: pd.DataFrame | None, season: str) -> pd.DataFrame:
    """Una fila per equip i partit jugat de la temporada, amb totes les mètriques."""
    s = m[(m.season == season) & (m.status == "played")]
    rows = []
    for r in s.itertuples():
        for side, opp in (("home", "away"), ("away", "home")):
            g = lambda c, sd: getattr(r, f"{sd}_{c}", np.nan)  # noqa: E731
            gf, ga = float(g("goals", side)), float(g("goals", opp))
            rows.append({"fixture_id": r.fixture_id, "kickoff": r.kickoff_utc, "team": getattr(r, side),
                         "venue": side, "gf": gf, "ga": ga, "pts": 3.0 if gf > ga else 1.0 if gf == ga else 0.0,
                         "xgf": g("xg", side), "xga": g("xg", opp), "shots": g("shots", side), "shots_a": g("shots", opp),
                         "sot": g("sot", side), "sot_a": g("sot", opp), "corners": g("corners", side),
                         "corners_a": g("corners", opp), "tilt": _tilt(g("shots", side), g("corners", side),
                                                                      g("shots", opp), g("corners", opp)),
                         "fouls": g("fouls", side), "yellow": g("yellow", side), "red": g("red", side),
                         "ht_gf": g("ht_goals", side), "cs": 100.0 * (ga == 0), "btts": 100.0 * (gf > 0 and ga > 0),
                         "over25": 100.0 * (gf + ga > 2.5)})
    df = pd.DataFrame(rows)
    if not len(df):
        return df
    if espn is not None and len(espn):
        e = espn[espn.stat.isin(ESPN_STATS) & espn.team.astype(str).str.len().gt(0)]
        wide = e.pivot_table(index=["fixture_id", "team"], columns="stat", values="value", aggfunc="first").reset_index()
        for c in PCT_FROM_FRACTION & set(wide.columns):
            wide[c] = wide[c] * 100 if wide[c].max() <= 1.5 else wide[c]
        df = df.merge(wide, on=["fixture_id", "team"], how="left")
    for c in ESPN_STATS + ["totalTackles", "interceptions", "foulsCommitted"]:
        if c not in df:
            df[c] = np.nan
    opp = df[["fixture_id", "team", "totalPasses"]].rename(columns={"team": "opp_team", "totalPasses": "opp_passes"})
    df = df.merge(opp, on="fixture_id", how="left")
    df = df[df.team != df.opp_team].drop(columns="opp_team").drop_duplicates(["fixture_id", "team"])
    return df


def _aggregate(g: pd.DataFrame) -> dict:
    out = {k: (float(g[k].mean()) if k in g and g[k].notna().any() else None) for k, *_ in METRICS
           if k not in DERIVED}
    sh, st, gl = g["shots"].sum(), g["sot"].sum(), g["gf"].sum()
    out["shot_acc"] = float(100 * st / sh) if g["shots"].notna().any() and sh else None
    out["conv"] = float(10 * gl / sh) if g["shots"].notna().any() and sh else None
    out["xgd"] = (out["xgf"] - out["xga"]) if out.get("xgf") is not None and out.get("xga") is not None else None

    def ratio(num, den, k=1.0, cols=None):
        """Quocient de sumes, només amb els partits que tenen totes dues dades."""
        cols = cols or []
        sub = g.dropna(subset=cols) if cols else g
        if not len(sub):
            return None
        n_, d_ = num(sub), den(sub)
        return float(k * n_ / d_) if d_ else None

    out["xg_per_shot"] = ratio(lambda x: x.xgf.sum(), lambda x: x.shots.sum(), cols=["xgf", "shots"])
    out["xga_per_shot"] = ratio(lambda x: x.xga.sum(), lambda x: x.shots_a.sum(), cols=["xga", "shots_a"])
    xg_rows = g.dropna(subset=["xgf", "xga"])
    out["finishing"] = float((xg_rows.gf - xg_rows.xgf).mean()) if len(xg_rows) else None
    out["prevented"] = float((xg_rows.xga - xg_rows.ga).mean()) if len(xg_rows) else None
    out["save_pct"] = ratio(lambda x: x.saves.sum(), lambda x: x.sot_a.sum(), 100, cols=["saves", "sot_a"])
    out["shot_share"] = ratio(lambda x: x.shots.sum(), lambda x: (x.shots + x.shots_a).sum(), 100, cols=["shots", "shots_a"])
    out["xg_share"] = ratio(lambda x: x.xgf.sum(), lambda x: (x.xgf + x.xga).sum(), 100, cols=["xgf", "xga"])
    out["ppda"] = ratio(lambda x: x.opp_passes.sum(), lambda x: (x.totalTackles + x.interceptions + x.foulsCommitted).sum(),
                        cols=["opp_passes", "totalTackles", "interceptions", "foulsCommitted"]) if "opp_passes" in g else None
    out["shots_per_goal"] = ratio(lambda x: x.shots.sum(), lambda x: x.gf.sum(), cols=["shots"])
    out["fouls_per_card"] = ratio(lambda x: x.fouls.sum(), lambda x: x.yellow.sum(), cols=["fouls", "yellow"])
    out["n"] = int(len(g))
    return out


def profiles(long: pd.DataFrame, cutoff) -> dict:
    """team -> {"all": mètriques, "home": a casa, "away": a fora, "rank": rànquing 1-20 de cada mètrica}."""
    if not len(long):
        return {}
    d = long[long.kickoff < pd.Timestamp(cutoff)]
    out = {}
    for team, g in d.groupby("team"):
        out[team] = {"all": _aggregate(g), "home": _aggregate(g[g.venue == "home"]),
                     "away": _aggregate(g[g.venue == "away"])}
    for key, _lab, _grp, better, *_ in METRICS:
        vals = {t: p["all"].get(key) for t, p in out.items() if p["all"].get(key) is not None}
        order = sorted(vals, key=lambda t: -vals[t] if better >= 0 else vals[t])
        for i, t in enumerate(order, start=1):
            out[t].setdefault("rank", {})[key] = i
    return out


def comparison(prof: dict, home: str, away: str) -> list[dict]:
    """Files per a la plantilla: mètrica, valors de cada equip (temporada i casa/fora) i rànquings."""
    if home not in prof or away not in prof:
        return []
    n = len(prof)
    rows = []
    for key, label, group, better, dec, suffix in METRICS:
        h, a = prof[home]["all"].get(key), prof[away]["all"].get(key)
        if h is None or a is None:
            continue
        top = max(abs(h), abs(a)) or 1.0
        rows.append({"key": key, "label": label, "group": group, "better": better, "dec": dec, "suffix": suffix,
                     "h": h, "a": a, "hv": prof[home]["home"].get(key), "av": prof[away]["away"].get(key),
                     "hr": prof[home].get("rank", {}).get(key), "ar": prof[away].get("rank", {}).get(key),
                     "hw": h / top, "aw": a / top, "n": n,
                     "edge": 0 if better == 0 or h == a else (1 if (h > a) == (better > 0) else -1)})
    return rows


BUCKETS = ["1-15", "16-30", "31-45+", "46-60", "61-75", "76-90+"]


def bucket(minute: int) -> int:
    """Franja de 15 minuts; el temps afegit compta en la franja on acaba la part (45+2 → 31-45, 90+4 → 76-90)."""
    if minute <= 15:
        return 0
    if minute <= 30:
        return 1
    if minute <= 45:
        return 2
    if minute <= 60:
        return 3
    if minute <= 75:
        return 4
    return 5


def goal_minutes(goals: pd.DataFrame, fixtures: pd.DataFrame, team: str, before=None) -> dict | None:
    """Gols marcats i encaixats per franges de 15 minuts en els partits de lliga de `fixtures` (abans de `before`).
    goals: fixture_id, team (qui el suma), minute. Només compten els partits on tenim tots els gols."""
    if goals is None or not len(goals):
        return None
    f = fixtures[((fixtures.home == team) | (fixtures.away == team)) & (fixtures.status == "played")]
    if before is not None:
        f = f[pd.to_datetime(f.kickoff_utc, utc=True) < pd.Timestamp(before)]
    g = goals[goals.fixture_id.isin(f.fixture_id)]
    covered = set(g.fixture_id)
    if not covered:
        return None
    real = g[g.team.astype(str).str.len() > 0].dropna(subset=["minute"])
    scored, conceded = [0] * 6, [0] * 6
    for r in real.itertuples():
        b = bucket(int(r.minute))
        if r.team == team:
            scored[b] += 1
        else:
            conceded[b] += 1
    return {"scored": scored, "conceded": conceded, "n": len(covered), "labels": BUCKETS,
            "total_scored": sum(scored), "total_conceded": sum(conceded)}
