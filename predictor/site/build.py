"""Construeix la web estàtica a partir de data/."""
from __future__ import annotations

import logging

import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

from ..markets import derive_markets
from ..models.base import outcome
from ..models.dixon_coles import DixonColesModel
from ..models.elo import EloModel
from ..predict import closing_prediction, lineup_prediction, load_versions, official_prediction
from ..teams import slugify
from ..crests import load_crests
from ..track import track_record
from ..standings import expected_points, simulate_season
from . import charts, explain, fmt
from .schedule_view import team_calendar
from .history_view import head_to_head, positions_by_match
from .team_profile import METRICS, comparison, goal_minutes, long_table, profiles

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES, STATIC = ROOT / "site" / "templates", ROOT / "site" / "static"

MODEL_NAMES = {"dixon-coles": "Model principal (Dixon–Coles + Elo)", "dixon-coles-sol": "Dixon–Coles sol", "dixon-coles-goals": "Dixon–Coles només amb gols", "dixon-coles-plus": "Dixon–Coles + baixes i calendari", "dixon-coles+abs": "Dixon–Coles + baixes", "dixon-coles+cal": "Dixon–Coles + calendari", "dixon-coles+both": "Dixon–Coles + baixes i calendari", "dixon-coles+onze": "Dixon–Coles amb l'onze confirmat", "poisson": "Poisson", "elo": "Elo",
               "frequencies": "Freqüències de la lliga", "mercat": "Mercat (quotes sense marge)"}
PART_NAMES = {"validation": "Validació 2022/23–2023/24", "test": "Test 2024/25–2025/26",
              "current": "Temporada actual (simulada)"}


def _env() -> Environment:
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=select_autoescape(["html"]),
                      trim_blocks=True, lstrip_blocks=True)
    env.filters.update(prob=fmt.prob, de=fmt.de, pct=fmt.pct, num=fmt.num, day=fmt.day, ddmm=fmt.ddmm, hour=fmt.hour, dt=fmt.datetime_ca, slug=slugify)
    env.globals.update(explain=explain, exp=math.exp, source_names={"football-data": "Football-Data", "openfootball": "openfootball"}, model_names=MODEL_NAMES, part_names=PART_NAMES, charts=charts)
    return env


def load_matches(data_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(data_dir / "processed" / "matches.csv")
    df["kickoff_utc"] = pd.to_datetime(df["kickoff_utc"], utc=True, format="mixed")
    return df.sort_values("kickoff_utc").reset_index(drop=True)


def _json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def current_season(m: pd.DataFrame, now: pd.Timestamp) -> str:
    past = m[m.kickoff_utc <= now]
    return str((past if len(past) else m).season.iloc[-1])


def standings(m: pd.DataFrame, season: str, now: pd.Timestamp, venue: str = "all", last: int | None = None) -> list[dict]:
    """Classificació. venue: "all", "home" (només partits a casa) o "away" (només a fora);
    last: només els últims N partits de cada equip."""
    s = m[(m.season == season)]
    teams = sorted(set(s.home) | set(s.away))
    tab = {t: dict(team=t, pj=0, g=0, e=0, p=0, gf=0, gc=0, pts=0, form=[]) for t in teams}
    played = s[(s.status == "played") & (s.kickoff_utc < now)].sort_values("kickoff_utc")
    if last:
        keep = set()
        for t in teams:
            mine = played[(played.home == t) | (played.away == t)].tail(last)
            keep |= {(fid, t) for fid in mine.fixture_id}
    for r in played.itertuples():
        hg, ag = int(r.home_goals), int(r.away_goals)
        for t, f, c, side in ((r.home, hg, ag, "home"), (r.away, ag, hg, "away")):
            if venue != "all" and side != venue:
                continue
            if last and (r.fixture_id, t) not in keep:
                continue
            row = tab[t]
            row["form"].append("V" if f > c else "E" if f == c else "D")
            row["pj"] += 1; row["gf"] += f; row["gc"] += c
            k = "g" if f > c else "e" if f == c else "p"
            row[k] += 1
            row["pts"] += {"g": 3, "e": 1, "p": 0}[k]
    rows = list(tab.values())
    for r in rows:
        r["dg"] = r["gf"] - r["gc"]
    return sorted(rows, key=lambda r: (-r["pts"], -r["dg"], -r["gf"], r["team"]))


def form(m: pd.DataFrame, team: str, now: pd.Timestamp, n: int = 5, probs_for=None) -> list[dict]:
    p = m[(m.status == "played") & (m.kickoff_utc < now) & ((m.home == team) | (m.away == team))].tail(n)
    out = []
    for r in p.itertuples():
        home = r.home == team
        f, c = (int(r.home_goals), int(r.away_goals)) if home else (int(r.away_goals), int(r.home_goals))
        p = probs_for(r.fixture_id) if probs_for else None
        # predicció des del punt de vista de l'equip: victòria, empat, derrota
        pred = None if p is None else ((p[0], p[1], p[2]) if home else (p[2], p[1], p[0]))
        out.append({"res": "V" if f > c else "E" if f == c else "D", "score": f"{f}-{c}",
                    "rival": r.away if home else r.home, "home": home, "kickoff": r.kickoff_utc, "pred": pred})
    return out



log = logging.getLogger(__name__)

POS_LINE = {0: "Porter", 1: "Defensa", 2: "Migcampista defensiu", 3: "Migcampista", 4: "Mitjapunta / extrem", 5: "Davanter"}


def pos_label(pos: str) -> str:
    """Posició d'ESPN (CD-L, AM-R...) en català planer."""
    if not pos or pos == "SUB":
        return ""
    base = POS_LINE[charts._line(pos)]
    side = charts._side(pos)
    if pos in ("LB", "RB", "LWB", "RWB"):
        base = "Lateral"
    elif pos.startswith("CD") or pos in ("CB", "SW"):
        base = "Central"
    return base + (" (esquerra)" if side == 0 else " (dreta)" if side == 2 else "")


def last_year(hist: list[tuple[str, float]], until) -> list[tuple[str, float]]:
    """Punts de l'Elo dels 365 dies anteriors a `until` (més enrere el gràfic queda massa comprimit)."""
    until = pd.Timestamp(until)
    end = until.tz_convert(None) if until.tzinfo else until
    start = (end - pd.Timedelta(days=365)).date().isoformat()
    return [(d, v) for d, v in hist if start <= d < end.date().isoformat() or (d == end.date().isoformat())]


FF_POS = {"POR": "Porter", "LE": "Lateral (esquerra)", "LD": "Lateral (dreta)", "DFC": "Central",
          "MC": "Migcampista", "ME": "Migcampista (esquerra)", "MD": "Migcampista (dreta)", "MP": "Mitjapunta",
          "EE": "Extrem (esquerra)", "ED": "Extrem (dreta)", "DEL": "Davanter"}


def pos_code(pos: str) -> str:
    """Abreviatura curta de la posició per a la taula (el nom complet va al títol)."""
    if not pos or pos == "SUB":
        return ""
    ln, side = charts._line(pos), charts._side(pos)
    if ln == 0:
        return "POR"
    if pos in ("LB", "LWB"):
        return "LE"
    if pos in ("RB", "RWB"):
        return "LD"
    if ln == 1:
        return "DFC"
    if ln == 2:
        return "PIV"
    if ln == 3:
        return {0: "ME", 2: "MD"}.get(side, "MC") if pos in ("LM", "RM") else "MC"
    if ln == 4:
        return {0: "EE", 2: "ED"}.get(side, "MP")
    return "DEL"


def data_quality(r, pred: dict, squads: dict | None, absences_meta: dict, m: pd.DataFrame, team_stats) -> dict:
    """Fiabilitat de les dades d'un partit, amb el que hi ha ara (no el que hi havia quan es va fer la predicció)."""
    q = pred.get("quality") or {}
    tier = q.get("tier", "–")
    items = []
    for x in q.get("reasons", []):
        if "Sense alineacions" in x:
            continue  # obsolet: ara hi ha lesions, sancions i alineacions
        items.append(("warn", x))
    if not any(k == "warn" for k, _ in items):
        items.append(("ok", "Tots dos equips tenen prou partits recents a Primera (20 o més) per estimar-ne bé la força."))
    ko = pd.Timestamp(r.kickoff_utc)
    win = m[(m.status == "played") & (m.kickoff_utc < ko) & (m.kickoff_utc >= ko - pd.Timedelta(days=1460))]
    for t in (r.home, r.away):
        g = win[(win.home == t) | (win.away == t)]
        if len(g):
            share = float(g.home_xg.notna().mean())
            kind = "ok" if share >= 0.9 else "info"
            items.append((kind, f"{t}: xG real en el {share:.0%} dels seus partits que fa servir el model"
                               + ("" if share >= 0.999 else "; a la resta, xG aproximat a partir dels xuts") + "."))
    fetched = absences_meta.get("fetched_utc")
    if fetched:
        n_abs = {t: sum(1 for a in absences_meta.get("rows", []) if a["team"] == t) for t in (r.home, r.away)}
        items.append(("ok", f"Lesionats i sancionats de FútbolFantasy, actualitzats el {fmt.datetime_ca(pd.Timestamp(fetched))}: "
                            f"{n_abs[r.home]} a {r.home} i {n_abs[r.away]} a {r.away}."))
    else:
        items.append(("warn", "No s'han pogut obtenir els lesionats i sancionats."))
    kind = (squads or {}).get("kind")
    src = (squads or {}).get("source")
    if kind == "onze":
        items.append(("ok", "Onzes oficials confirmats (ESPN) i predicció recalculada amb ells."))
    elif kind == "probable":
        items.append(("info", "Alineació probable de FútbolFantasy, amb la probabilitat de cada jugador de ser titular." if src == "futbolfantasy"
                      else "Alineació probable calculada per nosaltres (FútbolFantasy encara no l'ha publicada)."))
    elif kind == "real":
        items.append(("ok", "Onzes que van jugar, d'ESPN."))
    if team_stats is not None and len(team_stats):
        n = team_stats[team_stats.fixture_id.astype(str).str.startswith(str(r.season))].fixture_id.nunique()
        items.append(("ok", f"Estadístiques de partit (possessió, passades...) d'ESPN per a {n} partits d'aquesta temporada."))
    return {"tier": tier, "lines": items}


def team_stat_rows(prof: dict, team: str) -> list[dict]:
    """Totes les estadístiques d'un equip: valor, posició a la lliga, mitjana de la lliga i casa/fora."""
    if team not in prof:
        return []
    rows = []
    for key, label, group, better, dec, suffix in METRICS:
        v = prof[team]["all"].get(key)
        if v is None:
            continue
        vals = [p["all"].get(key) for p in prof.values() if p["all"].get(key) is not None]
        rows.append({"key": key, "label": label, "group": group, "better": better, "dec": dec, "suffix": suffix,
                     "v": v, "avg": float(np.mean(vals)), "rank": prof[team].get("rank", {}).get(key), "n": len(prof),
                     "home": prof[team]["home"].get(key), "away": prof[team]["away"].get(key)})
    return rows


def squad_rows(team: str, st: dict, roster: list[dict]) -> list[dict]:
    """Plantilla: jugadors de la llista d'ESPN + els que han jugat aquesta temporada (amb les seves dades de lliga)."""
    from ..availability import _norm
    by_id = dict(st)
    by_name = {_norm(str(v["name"])): k for k, v in st.items()}
    out, used = [], set()
    for a in roster:
        pid = a["id"] if a["id"] in by_id else by_name.get(_norm(str(a["name"])))
        s_ = by_id.get(pid, {}) if pid else {}
        used.add(pid)
        out.append({**{k: a.get(k) for k in ("name", "number", "age", "birth")},
                    "height": height_cm(a.get("height")),
                    "nationality": NATIONALITY_CA.get(a.get("nationality") or "", a.get("nationality")),
                    "pos": a.get("pos") or "", "pos_name": POS_ROSTER.get(a.get("pos") or "", a.get("pos_name") or ""),
                    "apps": s_.get("apps", 0), "starts": s_.get("starts", 0), "goals": s_.get("goals", 0),
                    "assists": s_.get("assists", 0), "yellow": s_.get("yellow", 0), "red": s_.get("red", 0), "in_roster": True})
    for pid, s_ in st.items():
        if pid in used:
            continue
        out.append({"name": s_["name"], "number": s_.get("number"), "age": None, "height": None, "weight": None,
                    "nationality": None, "birth": None, "pos": "", "pos_name": "", "apps": s_["apps"], "starts": s_["starts"],
                    "goals": s_["goals"], "assists": s_["assists"], "yellow": s_["yellow"], "red": s_["red"],
                    "in_roster": not roster})
    order = {"G": 0, "D": 1, "M": 2, "F": 3}
    for p in out:
        p["number"] = None if p["number"] is None or str(p["number"]) in ("", "nan") else str(p["number"]).removesuffix(".0")
    for p in out:
        p.setdefault("weight", None)
    return sorted(out, key=lambda p: (order.get(p["pos"], 4), -(p["apps"] or 0), p["name"]))


POS_ROSTER = {"G": "Porter", "D": "Defensa", "M": "Migcampista", "F": "Davanter"}
NATIONALITY_CA = {
    "Albania": "Albània", "Algeria": "Algèria", "Angola": "Angola", "Argentina": "Argentina", "Australia": "Austràlia",
    "Austria": "Àustria", "Belgium": "Bèlgica", "Bolivia": "Bolívia", "Brazil": "Brasil", "Cameroon": "Camerun",
    "Canada": "Canadà", "Cape Verde Islands": "Cap Verd", "Chile": "Xile", "Colombia": "Colòmbia",
    "Congo DR": "RD del Congo", "Croatia": "Croàcia", "Czechia": "Txèquia", "Denmark": "Dinamarca",
    "Dominican Republic": "República Dominicana", "Egypt": "Egipte", "England": "Anglaterra", "Finland": "Finlàndia",
    "France": "França", "Gabon": "Gabon", "Georgia": "Geòrgia", "Germany": "Alemanya", "Ghana": "Ghana",
    "Greece": "Grècia", "Guadeloupe": "Guadalupe", "Guinea": "Guinea", "Guinea-Bissau": "Guinea Bissau",
    "Hungary": "Hongria", "Iceland": "Islàndia", "Indonesia": "Indonèsia", "Israel": "Israel", "Italy": "Itàlia",
    "Ivory Coast": "Costa d'Ivori", "Japan": "Japó", "Kenya": "Kenya", "Malaysia": "Malàisia", "Mali": "Mali",
    "Mexico": "Mèxic", "Morocco": "Marroc", "Netherlands": "Països Baixos", "Nigeria": "Nigèria",
    "North Macedonia": "Macedònia del Nord", "Norway": "Noruega", "Poland": "Polònia", "Portugal": "Portugal",
    "Republic of Ireland": "Irlanda", "Romania": "Romania", "Russia": "Rússia", "Scotland": "Escòcia",
    "Senegal": "Senegal", "Serbia": "Sèrbia", "Slovakia": "Eslovàquia", "Slovenia": "Eslovènia",
    "South Korea": "Corea del Sud", "Spain": "Espanya", "Sweden": "Suècia", "Switzerland": "Suïssa", "Togo": "Togo",
    "Türkiye": "Turquia", "Turkey": "Turquia", "USA": "Estats Units", "Ukraine": "Ucraïna", "Uruguay": "Uruguai",
    "Venezuela": "Veneçuela", "Wales": "Gal·les", "Ecuador": "Equador", "Paraguay": "Paraguai", "Peru": "Perú",
    "Costa Rica": "Costa Rica", "Bosnia-Herzegovina": "Bòsnia i Hercegovina", "Montenegro": "Montenegro",
    "Northern Ireland": "Irlanda del Nord", "Equatorial Guinea": "Guinea Equatorial", "Tunisia": "Tunísia",
    "Honduras": "Hondures", "Panama": "Panamà", "Jamaica": "Jamaica", "Burkina Faso": "Burkina Faso",
    "Andorra": "Andorra", "Lithuania": "Lituània", "Latvia": "Letònia", "Estonia": "Estònia", "Bulgaria": "Bulgària",
}


def height_cm(h) -> str | None:
    """«6' 5"» o «1.96 m» → «196 cm»."""
    import re
    if not h:
        return None
    mm = re.match(r"\s*(\d+)'\s*(\d+)", str(h))
    if mm:
        return f"{round((int(mm.group(1)) * 12 + int(mm.group(2))) * 2.54)} cm"
    mm = re.match(r"\s*(\d)[.,](\d{2})\s*m", str(h))
    if mm:
        return f"{int(mm.group(1)) * 100 + int(mm.group(2))} cm"
    return str(h)


def compare_onze(track: dict, track_onze: dict) -> dict | None:
    """Mateixos partits, dues prediccions: l'oficial (24 h abans) i la de l'onze confirmat (uns 60 min abans)."""
    from ..evaluate import all_metrics
    off = {r["fid"]: r for r in track.get("rows", [])}
    pairs = [(off[r["fid"]], r) for r in track_onze.get("rows", []) if r["fid"] in off]
    if not pairs:
        return None
    y = np.array([["1", "X", "2"].index(o["result"]) for o, _ in pairs])
    res = {}
    for key, idx in (("official", 0), ("onze", 1)):
        P = np.array([pr[idx]["p"] for pr in pairs])
        res[key] = {**all_metrics(P, y), "hits": int(sum(pr[idx]["hit"] for pr in pairs)),
                    "p_result": float(np.mean([pr[idx]["p_result"] for pr in pairs]))}
    res["n"] = len(pairs)
    res["rows"] = [{"fid": o["fid"], "home": o["home"], "away": o["away"], "score": o["score"], "result": o["result"],
                    "p_off": o["p_result"], "p_onze": z["p_result"], "fav_off": o["fav"], "fav_onze": z["fav"],
                    "hit_off": o["hit"], "hit_onze": z["hit"]} for o, z in pairs][::-1]
    res["better"] = sum(r["p_onze"] > r["p_off"] for r in res["rows"])
    return res


def load_players(data_dir: Path) -> pd.DataFrame:
    """Convocatòries de lliga d'ESPN: històric de temporades anteriors + temporada actual."""
    frames = [pd.read_csv(p, dtype={"event_id": str, "player": str})
              for p in (data_dir / "external" / "espn_players.csv.gz", data_dir / "processed" / "espn_lineups.csv")
              if p.exists()]
    if not frames:
        return pd.DataFrame(columns=["event_id", "fixture_id", "date", "team", "player", "name", "status", "pos",
                                     "goals", "assists", "yellow", "red"])
    return pd.concat(frames, ignore_index=True).drop_duplicates(["event_id", "player"], keep="last")


def ff_squad(ff_team: list[dict], team: str, players: pd.DataFrame, when, season: str) -> dict:
    """Onze probable de FútbolFantasy amb el nom complet i el dorsal d'ESPN quan es pot relacionar."""
    from ..availability import _norm
    from ..ingest.futbolfantasy import formation_of, line_of
    from ..probable import match_player, season_stats
    st = season_stats(players, team, when, season_prefix=season)
    cands = {_norm(str(v["name"])): k for k, v in st.items()}
    out = []
    for p in ff_team:
        pid = match_player(p["name"], p.get("slug"), cands)
        espn = st.get(pid) if pid else None
        code = line_of(p["x"], p["y"], p.get("gk")) if p["starter"] and p.get("x") is not None else ""
        out.append({"id": pid, "name": espn["name"] if espn else p["name"], "short": p["name"],
                    "number": espn["number"] if espn else None, "starter": p["starter"], "pos": "",
                    "pos_code_ff": code, "xy": (p["x"], p["y"]) if p["starter"] and p.get("x") is not None else None,
                    "p_start": p.get("p_start")})
    starters = sorted((q for q in out if q["starter"]), key=lambda q: (-q["xy"][1], q["xy"][0]) if q["xy"] else (0, 0))
    bench = sorted((q for q in out if not q["starter"] and (q["p_start"] or 0) > 0), key=lambda q: -(q["p_start"] or 0))
    return {"formation": formation_of(ff_team), "players": starters + bench}


def match_squads(r, onze: dict | None, players: pd.DataFrame, absences: list[dict], now: pd.Timestamp,
                 ff: dict | None = None) -> dict | None:
    """Alineacions per a la fitxa: l'onze confirmat si hi és; si el partit ja s'ha jugat, el real d'ESPN;
    si no, l'alineació probable. A cada jugador s'hi afegeixen les estadístiques de lliga de la temporada."""
    from ..availability import _norm
    from ..probable import probable_xi, season_stats
    season = str(r.fixture_id).split("_")[0]
    teams = (r.home, r.away)
    lineups, changes, kind, source = {}, {}, None, "espn"
    if onze and onze.get("lineups") and all(t in onze["lineups"] for t in teams):
        kind = "onze"
        lineups = {t: {"formation": onze["lineups"][t].get("formation"),
                       "players": [dict(p) for p in onze["lineups"][t].get("players", [])]} for t in teams}
    elif r.status == "played":
        rows = players[players.fixture_id == r.fixture_id]
        if len(rows) and set(teams) <= set(rows.team):
            kind = "real"
            for t in teams:
                tr = rows[rows.team == t]
                fm = tr["formation"].dropna() if "formation" in tr else pd.Series(dtype=str)
                lineups[t] = {"formation": fm.iloc[0] if len(fm) else None,
                              "players": [{"id": str(x.player), "name": x.name, "short": getattr(x, "short", None)
                                           if isinstance(getattr(x, "short", None), str) else x.name,
                                           "number": getattr(x, "number", None), "pos": (x.pos if isinstance(x.pos, str) else "") if x.status == "start" else "",
                                           "starter": x.status == "start"} for x in tr.itertuples()]}
    elif r.kickoff_utc > now and ff and ff.get(r.fixture_id):
        kind, source = "probable", "futbolfantasy"
        e = ff[r.fixture_id]
        lineups = {r.home: ff_squad(e["home"], r.home, players, r.kickoff_utc, season),
                   r.away: ff_squad(e["away"], r.away, players, r.kickoff_utc, season)}
        changes = {t: [] for t in teams}
    elif r.kickoff_utc > now:
        lus = {}
        for t in teams:
            out = [a["player"] for a in absences if a["team"] == t and a.get("p_play", 0) < 0.5]
            lus[t] = probable_xi(players, t, r.kickoff_utc, out)
        if all(lus.values()):
            kind = "probable"
            lineups = lus
            changes = {t: lus[t]["changes"] for t in teams}
    if not kind:
        return None
    doubts = {(a["team"], _norm(a["player"])): a for a in absences if 0.5 <= a.get("p_play", 0) < 1}
    for t in teams:
        st = season_stats(players, t, r.kickoff_utc, season_prefix=season)
        by_name = {_norm(str(v["name"])): v for v in st.values()}
        for p in lineups[t]["players"]:
            num = p.get("number")
            p["number"] = None if num is None or num != num else str(num).removesuffix(".0")
            p["st"] = st.get(str(p.get("id"))) or by_name.get(_norm(str(p.get("name") or "")))
            if not p["number"] and p["st"]:
                p["number"] = p["st"]["number"]
            p["pos_ca"] = pos_label(p.get("pos") or "")
            p["pos_code"] = p.get("pos_code_ff") or pos_code(p.get("pos") or "")
            if p.get("pos_code_ff"):
                p["pos_ca"] = FF_POS[p["pos_code_ff"]]
            p.setdefault("p_start", None)
            y = (p["st"] or {}).get("yellow", 0)
            p["card_risk"] = bool(y) and y % 5 == 4  # a LaLiga, 5 grogues = 1 partit de sanció (cicles de 5)
            d = doubts.get((t, _norm(str(p.get("name") or "")))) if kind == "probable" else None
            p["doubt"] = d["status"] if d else None
    return {"kind": kind, "lineups": lineups, "changes": changes, "source": source,
            "based_on": {t: lineups[t].get("based_on") for t in teams}}


def build_site(data_dir: Path, out_dir: Path, now: pd.Timestamp) -> None:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    pred_dir = data_dir / "predictions"
    m = load_matches(data_dir)
    status = _json(data_dir / "processed" / "status.json") or {}
    backtest = _json(data_dir / "reports" / "backtest.json")
    season = current_season(m, now)
    env = _env()
    env.globals["crests"] = load_crests(data_dir / "processed" / "crests.json")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "partit").mkdir(parents=True)
    (out_dir / "equip").mkdir()
    shutil.copy(STATIC / "style.css", out_dir / "style.css")

    elo = EloModel()
    elo.fit(m, now)
    elo_hist: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for ko, team, rating in elo.history_ratings:
        elo_hist[team].append((str(ko.date()), rating))

    import hashlib
    css_v = hashlib.md5((STATIC / "style.css").read_bytes()).hexdigest()[:8]  # força el navegador a baixar el CSS nou
    common = dict(now=now, season=season, status=status, css_v=css_v,
                  updated=status.get("last_success_utc") or now.isoformat())

    def render(name: str, path: str, **ctx) -> None:
        depth = path.count("/")
        html = env.get_template(name).render(root="../" * depth, page=name, **common, **ctx)
        (out_dir / path).write_text(html)

    # partits amb predicció
    fixtures_with_preds = {p.name for p in pred_dir.iterdir()} if pred_dir.exists() else set()
    match_rows = {r.fixture_id: r for r in m.itertuples() if r.fixture_id in fixtures_with_preds}

    def card(r) -> dict:
        # partits pendents: la versió més recent (amb l'onze si ja n'hi ha); jugats: l'oficial, la que s'avalua
        if r.status != "played":
            regular = [v for v in load_versions(r.fixture_id, pred_dir) if v.get("stage") != "onze"]
            off = lineup_prediction(r.fixture_id, r.kickoff_utc, pred_dir) or (regular[-1] if regular else None)
        else:
            off = official_prediction(r.fixture_id, r.kickoff_utc, pred_dir)
        return {"fid": r.fixture_id, "home": r.home, "away": r.away, "kickoff": r.kickoff_utc,
                "played": r.status == "played", "pred": off,
                "score": f"{int(r.home_goals)}-{int(r.away_goals)}" if r.status == "played" else None,
                "outcome": int(outcome(r.home_goals, r.away_goals)) if r.status == "played" else None,
                "link": r.fixture_id in fixtures_with_preds}

    upcoming = m[(m.status == "scheduled") & (m.kickoff_utc > now) & (m.kickoff_utc <= now + pd.Timedelta(days=7))]
    days: dict[str, list] = defaultdict(list)
    for r in upcoming.itertuples():
        days[fmt.day(r.kickoff_utc)].append(card(r))
    # partits començats que encara no tenen resultat (en joc o pendents de l'actualització)
    live = [card(r) for r in m[(m.status == "scheduled") & (m.kickoff_utc <= now)
                               & (m.kickoff_utc > now - pd.Timedelta(days=4))].itertuples()]
    recent = [card(r) for r in m[(m.status == "played") & (m.kickoff_utc < now) & (m.season == season)]
              .tail(10).iloc[::-1].itertuples()]
    later = m[(m.status == "scheduled") & (m.kickoff_utc > now + pd.Timedelta(days=7))].head(1)
    render("index.html", "index.html", days=dict(days), recent=recent, live=live,
           next_after=later.kickoff_utc.iloc[0] if len(later) else None)

    table = standings(m, season, now)
    for row in table:
        row["elo"] = elo.ratings.get(row["team"])

    bt_path = data_dir / "reports" / "backtest_predictions.csv"
    bt = {}
    if bt_path.exists():
        b = pd.read_csv(bt_path)
        b = b[b.model == "dixon-coles"]
        bt = {r.fixture_id: (r.p_home, r.p_draw, r.p_away) for r in b.itertuples()}
    kick = dict(zip(m.fixture_id, m.kickoff_utc))

    def probs_for(fid):
        off = official_prediction(fid, kick[fid], pred_dir) if fid in fixtures_with_preds else None
        if off and pd.Timestamp(off["generated_at"]) < kick[fid]:
            mk = off["markets"]
            return mk["p_home"], mk["p_draw"], mk["p_away"]
        return bt.get(fid)

    from functools import lru_cache
    probs_for = lru_cache(maxsize=None)(probs_for)

    players = load_players(data_dir)
    absences_meta = _json(data_dir / "processed" / "injuries.json") or {}
    absences = absences_meta.get("rows", [])
    ff_lineups = _json(data_dir / "processed" / "ff_lineups.json") or {}
    other_path = data_dir / "external" / "other_competitions.csv"
    other = (pd.read_csv(other_path, dtype=str).fillna("") if other_path.exists() else pd.DataFrame())
    other = other[other.date.astype(str).str.len() > 0] if len(other) else None
    gpath = data_dir / "processed" / "espn_goals.csv"
    goals = pd.read_csv(gpath, dtype={"event_id": str}) if gpath.exists() else None
    h2h_path = data_dir / "external" / "h2h_extra.csv"
    h2h_extra = pd.read_csv(h2h_path) if h2h_path.exists() else None
    ts_path = data_dir / "processed" / "espn_team_stats.csv"
    team_stats = pd.read_csv(ts_path) if ts_path.exists() else None
    longs: dict[str, pd.DataFrame] = {}
    prof_cache: dict[tuple, dict] = {}

    pos_cache: dict[tuple, dict] = {}

    def match_goal_minutes(r) -> list | None:
        out = []
        for t, col in ((r.home, charts.HOME), (r.away, charts.AWAY)):
            gm = goal_minutes(goals, m[m.season == r.season], t, before=r.kickoff_utc)
            if not gm:
                return None
            out.append({"team": t, "gm": gm, "svg": charts.goal_minutes_chart(gm, col, f"Gols {fmt.de(t)} per franges de 15 minuts")})
        return out

    def trajectory(r) -> str:
        ssn = str(r.season)
        cutoff = min(r.kickoff_utc, now)
        key = (ssn, cutoff.floor("D") if r.kickoff_utc > now else cutoff)
        if key not in pos_cache:
            pos_cache[key] = positions_by_match(m, ssn, cutoff)
        pos = pos_cache[key]
        n = len(pos) or 20
        return charts.position_chart({r.home: pos.get(r.home, []), r.away: pos.get(r.away, [])}, n_teams=n,
                                     n_rounds=2 * (n - 1))

    def preview(r) -> list[dict]:
        ssn = str(r.season)
        if ssn not in longs:
            longs[ssn] = long_table(m, team_stats, ssn)
        cutoff = min(r.kickoff_utc, now)
        key = (ssn, cutoff.floor("D") if r.kickoff_utc > now else cutoff)
        if key not in prof_cache:
            prof_cache[key] = profiles(longs[ssn], cutoff)
        return comparison(prof_cache[key], r.home, r.away)
    for fid, r in match_rows.items():
        all_versions = load_versions(fid, pred_dir)
        versions = [v for v in all_versions if v.get("stage") != "onze"] or all_versions
        off = official_prediction(fid, r.kickoff_utc, pred_dir)
        onze = lineup_prediction(fid, r.kickoff_utc, pred_dir)
        latest = versions[-1]
        shown = latest
        shown = shown or latest
        try:
            squads = match_squads(r, onze, players, absences, now, ff_lineups)
        except Exception as exc:  # noqa: BLE001 — una alineació mal formada no ha de tombar la web
            log.warning("Alineacions %s: %s", fid, exc)
            squads = None
        try:
            cals = [team_calendar(t, r.kickoff_utc, fid, m, other) for t in (r.home, r.away)]
        except Exception as exc:  # noqa: BLE001
            log.warning("Calendari %s: %s", fid, exc)
            cals = None
        dq = data_quality(r, shown, squads, absences_meta, m, team_stats)
        render("match.html", f"partit/{fid}.html", r=r, versions=versions, pred=shown, official=off, onze=onze,
               squads=squads, dq=dq, cals=cals, cmp=preview(r), pos_chart=trajectory(r), gm_charts=match_goal_minutes(r),
               h2h=head_to_head(r.home, r.away, r.kickoff_utc, m, other, extra=h2h_extra),
               played=r.status == "played", score=card(r)["score"], outcome=card(r)["outcome"],
               form_home=form(m, r.home, r.kickoff_utc, probs_for=probs_for),
               form_away=form(m, r.away, r.kickoff_utc, probs_for=probs_for),
               elo_chart=charts.line_chart({r.home: last_year(elo_hist.get(r.home, []), r.kickoff_utc),
                                            r.away: last_year(elo_hist.get(r.away, []), r.kickoff_utc)},
                                           label="rating Elo"))

    if season not in longs:
        longs[season] = long_table(m, team_stats, season)
    cur = profiles(longs[season], now)
    rosters = (_json(data_dir / "processed" / "espn_rosters.json") or {}).get("teams", {})
    from ..probable import season_stats
    for row in table:
        t = row["team"]
        tm = m[(m.season == season) & ((m.home == t) | (m.away == t))]
        st = season_stats(players, t, now, season_prefix=season)
        squad = squad_rows(t, st, rosters.get(t, []))
        scorers = sorted((p for p in squad if p["goals"]), key=lambda p: (-p["goals"], -p["assists"], p["name"]))[:8]
        assisters = sorted((p for p in squad if p["assists"]), key=lambda p: (-p["assists"], -p["goals"], p["name"]))[:8]
        gm = goal_minutes(goals, m[m.season == season], t)
        render("team.html", f"equip/{slugify(t)}.html", team=t, row=row, form=form(m, t, now, 10, probs_for=probs_for),
               fixtures=[card(r) for r in tm.itertuples()],
               elo_chart=charts.line_chart({t: last_year(elo_hist.get(t, []), now)}, label="rating Elo"),
               elo=elo.ratings.get(t), stats=team_stat_rows(cur, t), scorers=scorers, assisters=assisters,
               gm=gm, gm_chart=charts.goal_minutes_chart(gm, title=f"Gols {fmt.de(t)} per franges de 15 minuts") if gm else None,
               n_squad=len(squad))
        render("squad.html", f"equip/{slugify(t)}-plantilla.html", team=t, squad=squad,
               has_roster=bool(rosters.get(t)), roster_date=(_json(data_dir / "processed" / "espn_rosters.json") or {}).get("fetched_utc"))

    # pàgina d'Estadística: totes les mètriques de cada equip per als gràfics de dispersió
    crests = env.globals["crests"]
    codes = {"FC Barcelona": "FCB", "Real Madrid": "RMA", "Atlético de Madrid": "ATM", "Athletic Club": "ATH",
             "Real Betis": "BET", "Real Sociedad": "RSO", "Rayo Vallecano": "RAY", "Racing de Santander": "RAC",
             "Málaga": "MAL", "Deportivo": "DEP", "Celta": "CEL", "Alavés": "ALA"}
    stat_teams = [{"team": t, "short": codes.get(t, t[:3].upper()), "crest": crests.get(t),
                   "link": f"equip/{slugify(t)}.html", "v": {k: p["all"].get(k) for k, *_ in METRICS}}
                  for t, p in sorted(cur.items())]
    meta = [{"key": k, "label": lab, "group": grp, "better": b, "dec": d, "suffix": suf} for k, lab, grp, b, d, suf in METRICS]
    groups = list(dict.fromkeys(x["group"] for x in meta))
    presets = [{"label": "Atac i defensa (xG)", "x": "xgf", "y": "xga"},
               {"label": "Gols vs xG a favor", "x": "xgf", "y": "gf", "diag": True},
               {"label": "Gols encaixats vs xG en contra", "x": "xga", "y": "ga", "diag": True},
               {"label": "Punts vs diferència d'xG", "x": "xgd", "y": "pts"},
               {"label": "Possessió vs Tilt", "x": "possessionPct", "y": "tilt"},
               {"label": "Xuts fets vs rebuts", "x": "shots", "y": "shots_a"},
               {"label": "Punteria: xuts vs % a porteria", "x": "shots", "y": "shot_acc"},
               {"label": "Passades vs encert", "x": "totalPasses", "y": "passPct"},
               {"label": "Joc dur: faltes vs grogues", "x": "fouls", "y": "yellow"},
               {"label": "Qualitat d'ocasions (xG per xut)", "x": "xg_per_shot", "y": "xga_per_shot"},
               {"label": "Finalització vs porteria", "x": "finishing", "y": "prevented"},
               {"label": "Domini: % xuts vs % xG", "x": "shot_share", "y": "xg_share"},
               {"label": "Pressió (PPDA aprox.) vs possessió", "x": "possessionPct", "y": "ppda"},
               {"label": "Punts vs % de l'xG", "x": "xg_share", "y": "pts"},
               {"label": "Rànquing: xG a favor", "x": "xgf", "y": ""},
               {"label": "Rànquing: possessió", "x": "possessionPct", "y": ""}]
    render("stats.html", "estadistica.html", metrics=meta, groups=groups, teams=stat_teams, presets=presets,
           n_matches=int(len(longs[season]) // 2) if len(longs[season]) else 0)

    track = track_record(m, pred_dir, now)
    track_onze = track_record(m, pred_dir, now, pick=lineup_prediction)
    onze_cmp = compare_onze(track, track_onze)
    onze_bt = {part: {k: (backtest or {}).get("summary", {}).get(k, {}).get(part) for k in ("dixon-coles", "dixon-coles+onze")}
               for part in ("validation", "test", "current")}
    render("track.html", "encerts.html", track=track, track_onze=track_onze, onze_cmp=onze_cmp, onze_bt=onze_bt)

    dc = DixonColesModel(half_life_days=status.get("half_life_days", 365), xg_weight=status.get("xg_weight", 0.0))
    dc.fit(m, now)
    strengths = []
    for row in table:
        a, d = dc.team_params(row["team"])
        strengths.append({"team": row["team"], "attack": float(np.exp(a)), "defense": float(np.exp(d)),
                          "n": dc.n_matches.get(row["team"], 0)})
    strengths.sort(key=lambda x: x["attack"] / x["defense"], reverse=True)
    example = None
    nxt = upcoming[upcoming.fixture_id.isin(fixtures_with_preds)].head(1)
    pair = (nxt.home.iloc[0], nxt.away.iloc[0], nxt.fixture_id.iloc[0]) if len(nxt) else (
        (strengths[0]["team"], strengths[-1]["team"], None) if len(strengths) >= 2 else None)
    if pair and dc.attack:
        h, a, fid = pair
        f = dc.predict(h, a)
        (ah, dh), (aa, da) = dc.team_params(h), dc.team_params(a)
        example = {"home": h, "away": a, "fid": fid, "base": float(np.exp(dc.mu)),
                   "home_adv": float(np.exp(dc.home_adv)), "att_h": float(np.exp(ah)), "def_h": float(np.exp(dh)),
                   "att_a": float(np.exp(aa)), "def_a": float(np.exp(da)), "lam_h": f.lam_home,
                   "lam_a": f.lam_away, "rho": dc.rho, "grid": f.grid, "mk": derive_markets(f.grid)}
    recent5 = m[(m.status == "played") & (m.kickoff_utc < now) & (m.kickoff_utc >= now - pd.Timedelta(days=5 * 365))]
    facts = None
    if len(recent5):
        y = outcome(recent5.home_goals.astype(int), recent5.away_goals.astype(int))
        facts = {"n": int(len(recent5)), "p_home": float((y == 0).mean()), "p_draw": float((y == 1).mean()),
                 "p_away": float((y == 2).mean()), "goals": float((recent5.home_goals + recent5.away_goals).mean()),
                 "home_goals": float(recent5.home_goals.mean()), "away_goals": float(recent5.away_goals.mean())}
    xtable = expected_points(m, season, now, probs_for)
    projection = simulate_season(m, dc, season, now, n=10000) if dc.attack else []
    n = len(table)
    zones = {}
    for i, row in enumerate(table, start=1):
        zones[row["team"]] = "ucl" if i <= 4 else "uel" if i == 5 else "uecl" if i == 6 else "rel" if i > n - 3 else ""
    tables = {"all": table, "home": standings(m, season, now, venue="home"),
              "away": standings(m, season, now, venue="away"), "last5": standings(m, season, now, last=5)}
    for tb in tables.values():
        for row in tb:
            row["elo"] = elo.ratings.get(row["team"])
    render("standings.html", "classificacio.html", table=table, tables=tables, xtable=xtable, projection=projection,
           n_teams=n, zones=zones, real_pos={row["team"]: i for i, row in enumerate(table, start=1)})

    effects = None
    if len(features_df := (pd.read_csv(data_dir / "processed" / "context.csv", index_col="fixture_id")
                           if (data_dir / "processed" / "context.csv").exists() else pd.DataFrame())):
        from ..models.adjusted import AdjustedDCModel, EFFECTS
        am = AdjustedDCModel(features=features_df, half_life_days=status.get("half_life_days", 365),
                             xg_weight=status.get("xg_weight", 0.0), use="both")
        am.fit(m, now)
        effects = {k: float(b) for k, b in zip(EFFECTS, am.beta)}
    render("how.html", "com-funciona.html", strengths=strengths, example=example, facts=facts, effects=effects,
           use_context=status.get("use_context", False),
           half_life=status.get("half_life_days", 365), xg_weight=status.get("xg_weight", 0.0))

    render("performance.html", "rendiment.html", backtest=backtest, live=track["metrics"], onze_cmp=onze_cmp, onze_bt=onze_bt,
           calib=charts.calibration_plot(backtest["calibration_dixon_coles_test"]) if backtest and backtest.get("calibration_dixon_coles_test") else None)
    render("methodology.html", "metodologia.html")
