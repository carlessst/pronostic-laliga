"""API pública d'ESPN (sense clau): alineacions i targetes de LaLiga i dates dels partits de
Champions, Europa League, Conference League, Copa i Supercopa. S'identifica amb el User-Agent del
projecte, fa poques peticions i guarda tot en memòria cau perquè no es repeteixin."""
from __future__ import annotations

import json
import logging
import re
import time
import urllib.request
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from ..schema import make_fixture_id
from ..teams import UnknownTeamError, canonical_team

log = logging.getLogger(__name__)
BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
UA = "pronostic-laliga/0.1 (https://github.com/carlessst/pronostic-laliga; ús personal)"
OTHER = {"uefa.champions": "Champions League", "uefa.europa": "Europa League",
         "uefa.europa.conf": "Conference League", "esp.copa_del_rey": "Copa del Rei", "esp.super_cup": "Supercopa"}

Fetch = Callable[[str], dict]


def http_get(path: str) -> dict:
    req = urllib.request.Request(f"{BASE}/{path}", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    time.sleep(0.3)
    return data


def _canon(name: str) -> str | None:
    try:
        return canonical_team(name)
    except UnknownTeamError:
        return None


def _months(start: str, end: pd.Timestamp) -> list[str]:
    return [p.strftime("%Y%m") for p in pd.period_range(start, end.tz_convert(None).to_period("M"), freq="M")]


def _events(data: dict) -> list[dict]:
    out = []
    for e in data.get("events", []):
        comp = (e.get("competitions") or [{}])[0]
        teams = {c.get("homeAway"): c for c in comp.get("competitors", [])}
        if "home" not in teams or "away" not in teams:
            continue
        out.append({"event_id": str(e["id"]), "date": e["date"],
                    "completed": bool(comp.get("status", {}).get("type", {}).get("completed")),
                    "home": teams["home"]["team"]["displayName"], "away": teams["away"]["team"]["displayName"],
                    "home_id": teams["home"]["team"]["id"], "away_id": teams["away"]["team"]["id"],
                    "home_score": teams["home"].get("score"), "away_score": teams["away"].get("score")})
    return out


def update_other_competitions(cache: Path, now: pd.Timestamp, fetch: Fetch = http_get,
                              start: str = "2015-07") -> pd.DataFrame:
    """Partits d'altres competicions amb algun equip de LaLiga. Només es demanen els mesos que falten
    i els dos últims (que encara poden canviar). Un mes sense partits es marca amb una fila buida."""
    cache = Path(cache)
    cols = ["month", "competition", "date", "home", "away", "home_goals", "away_goals"]
    df = pd.read_csv(cache, dtype=str).fillna("") if cache.exists() else pd.DataFrame(columns=cols)
    if "home_goals" not in df.columns:  # memòria cau sense resultats (versió anterior): es refà sencera una vegada
        df = pd.DataFrame(columns=cols)
    have = set(df.month)
    months = _months(start, now + pd.Timedelta(days=31))  # també el mes vinent: calendari de les pròximes setmanes
    todo = [m for m in months if m not in have] + [m for m in months[-3:] if m in have]
    for month in todo:
        rows = []
        try:
            for code in OTHER:
                for e in _events(fetch(f"{code}/scoreboard?dates={month}")):
                    h, a = _canon(e["home"]), _canon(e["away"])
                    if h or a:
                        done = e["completed"] and e.get("home_score") not in (None, "")
                        rows.append({"month": month, "competition": OTHER[code], "date": e["date"],
                                     "home": h or e["home"], "away": a or e["away"],
                                     "home_goals": e["home_score"] if done else "", "away_goals": e["away_score"] if done else ""})
        except Exception as exc:  # noqa: BLE001 - es tornarà a provar a la propera execució
            log.warning("ESPN altres competicions %s: %s", month, exc)
            break
        rows = rows or [{"month": month, "competition": "", "date": "", "home": "", "away": "", "home_goals": "", "away_goals": ""}]
        df = pd.concat([df[df.month != month], pd.DataFrame(rows, columns=cols)], ignore_index=True)
    if len(df):
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.sort_values(["month", "date"]).to_csv(cache, index=False)
    return df


def other_matches(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.date.astype(str).str.len() > 0]


def laliga_matches(season: str, now: pd.Timestamp, fetch: Fetch = http_get) -> pd.DataFrame:
    """Resultats i calendari de LaLiga de la temporada (ESPN publica el resultat en acabar el partit)."""
    from ._common import make_row, to_frame
    y = int(season[:4])
    rows = []
    for month in [m for m in _months(f"{y}-08", now + pd.Timedelta(days=40)) if m <= f"{y + 1}06"]:
        try:
            evs = _events(fetch(f"esp.1/scoreboard?dates={month}"))
        except Exception as exc:  # noqa: BLE001
            log.warning("ESPN resultats %s: %s", month, exc)
            continue
        for e in evs:
            h, a = _canon(e["home"]), _canon(e["away"])
            if not (h and a):
                continue
            done = e["completed"] and e["home_score"] not in (None, "") and e["away_score"] not in (None, "")
            rows.append(make_row(season, pd.Timestamp(e["date"]), h, a,
                                 int(e["home_score"]) if done else None, int(e["away_score"]) if done else None,
                                 source="espn"))
    return to_frame(rows)


def parse_summary(data: dict) -> tuple[list[dict], list[dict]]:
    """Convocatòria (titulars i suplents) i targetes d'un partit."""
    squad, cards = [], []
    for r in data.get("rosters", []):
        team = _canon(r.get("team", {}).get("displayName", ""))
        for p in r.get("roster", []):
            a = p.get("athlete", {})
            squad.append({"team": team, "player": str(a.get("id")), "name": a.get("displayName"),
                          "status": "start" if p.get("starter") else "bench",
                          "pos": (p.get("position") or {}).get("abbreviation", ""),
                          "number": p.get("jersey"), "short": a.get("shortName") or a.get("displayName"),
                          "formation": r.get("formation"), "subbed_in": bool(p.get("subbedIn"))})
    for k in data.get("keyEvents", []):
        t = k.get("type", {}).get("type", "")
        if k.get("scoringPlay") and "own goal" not in (k.get("text") or "").lower():
            parts = k.get("participants", [])
            team_g = _canon(k.get("team", {}).get("displayName", ""))
            if parts:
                cards.append({"team": team_g, "player": str(parts[0].get("athlete", {}).get("id")), "card": "goal"})
            if len(parts) > 1:
                cards.append({"team": team_g, "player": str(parts[1].get("athlete", {}).get("id")), "card": "assist"})
        if t in ("yellow-card", "red-card", "yellow-red-card"):
            for part in k.get("participants", [])[:1]:
                cards.append({"team": _canon(k.get("team", {}).get("displayName", "")),
                              "player": str(part.get("athlete", {}).get("id")), "card": t})
    return squad, cards


def lineup_rows(e: dict, season: str, h: str, a: str, squad: list[dict], cards: list[dict]) -> list[dict]:
    yel = {c["player"] for c in cards if c["card"] == "yellow-card"}
    red = {c["player"] for c in cards if c["card"] in ("red-card", "yellow-red-card")}
    goals = pd.Series([c["player"] for c in cards if c["card"] == "goal"]).value_counts().to_dict()
    assists = pd.Series([c["player"] for c in cards if c["card"] == "assist"]).value_counts().to_dict()
    return [{"event_id": e["event_id"], "fixture_id": make_fixture_id(season, h, a), "date": e["date"],
             "team": s["team"], "player": s["player"], "name": s["name"], "status": s["status"], "pos": s.get("pos", ""),
             "goals": int(goals.get(s["player"], 0)), "assists": int(assists.get(s["player"], 0)),
             "yellow": int(s["player"] in yel), "red": int(s["player"] in red),
             "number": s.get("number"), "short": s.get("short"), "formation": s.get("formation"),
             "subbed_in": int(bool(s.get("subbed_in")))} for s in squad if s["team"]]


def update_laliga_lineups(cache: Path, season: str, now: pd.Timestamp, fetch: Fetch = http_get) -> pd.DataFrame:
    """Convocatòries i targetes dels partits de LaLiga jugats aquesta temporada (només els que falten)."""
    cache = Path(cache)
    cols = ["event_id", "fixture_id", "date", "team", "player", "name", "status", "pos", "goals", "assists",
            "yellow", "red", "number", "short", "formation", "subbed_in"]
    df = pd.read_csv(cache, dtype={"event_id": str, "player": str}) if cache.exists() else pd.DataFrame(columns=cols)
    if "subbed_in" not in df.columns:  # memòria cau d'una versió anterior (sense dorsals ni formació): es refà
        df = pd.DataFrame(columns=cols)
    have = set(df.event_id.astype(str))
    y = int(season[:4])
    months = [m for m in _months(f"{y}-08", now) if m <= f"{y + 1}06"]
    rows = []
    ids_path = cache.parent / "espn_team_ids.json"
    team_ids = json.loads(ids_path.read_text()) if ids_path.exists() else {}
    for month in months:
        try:
            evs = _events(fetch(f"esp.1/scoreboard?dates={month}"))
        except Exception as exc:  # noqa: BLE001
            log.warning("ESPN LaLiga %s: %s", month, exc)
            break
        for e in evs:
            for nm, tid in ((e["home"], e.get("home_id")), (e["away"], e.get("away_id"))):
                if _canon(nm) and tid:
                    team_ids[_canon(nm)] = str(tid)
            if not e["completed"] or e["event_id"] in have:
                continue
            h, a = _canon(e["home"]), _canon(e["away"])
            if not (h and a):
                continue
            try:
                squad, cards = parse_summary(fetch(f"esp.1/summary?event={e['event_id']}"))
            except Exception as exc:  # noqa: BLE001
                log.warning("ESPN partit %s: %s", e["event_id"], exc)
                continue
            rows += lineup_rows(e, season, h, a, squad, cards)
    if team_ids:
        cache.parent.mkdir(parents=True, exist_ok=True)
        ids_path.write_text(json.dumps(team_ids, ensure_ascii=False, indent=1, sort_keys=True))
    if rows:
        df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, index=False)
    return df


_CLOCK = re.compile(r"(\d+)'?\s*(?:\+\s*(\d+))?")


def parse_goal_events(data: dict, home: str, away: str, home_goals: int | None = None,
                      away_goals: int | None = None) -> list[dict] | None:
    """Gols d'un partit amb el minut: equip que el suma, minut, temps afegit, autogol i penal.

    ESPN no sempre deixa clar a quin equip s'atribueix un autogol: si els gols per equip no quadren amb el
    resultat, es proven els autogols a l'altre equip; si tampoc quadren, es torna None (millor sense dada que
    amb una dada falsa)."""
    goals = []
    for k in data.get("keyEvents", []):
        if not k.get("scoringPlay"):
            continue
        text = (k.get("text") or "").lower()
        typ = (k.get("type", {}).get("text") or k.get("type", {}).get("type") or "").lower()
        own = "own goal" in text or "own-goal" in typ or "own goal" in typ
        pen = "penalty" in text or "penalty" in typ
        team = _canon(k.get("team", {}).get("displayName", ""))
        clock = (k.get("clock") or {}).get("displayValue") or ""
        mm = _CLOCK.search(str(clock))
        if mm:
            minute, extra = int(mm.group(1)), int(mm.group(2) or 0)
        else:
            sec = (k.get("clock") or {}).get("value")
            if sec is None:
                continue
            minute, extra = int(np.ceil(float(sec) / 60)), 0
        parts = k.get("participants", [])
        goals.append({"team": team, "minute": minute, "extra": extra, "own_goal": own, "penalty": pen,
                      "player": str(parts[0].get("athlete", {}).get("id")) if parts else ""})
    if home_goals is None or away_goals is None:
        return goals

    def counts(gs):
        return sum(g["team"] == home for g in gs), sum(g["team"] == away for g in gs)

    if counts(goals) == (home_goals, away_goals):
        return goals
    swapped = [dict(g, team=(away if g["team"] == home else home)) if g["own_goal"] else g for g in goals]
    if counts(swapped) == (home_goals, away_goals):
        return swapped
    return None


def parse_team_stats(data: dict) -> list[dict]:
    """Estadístiques d'equip del resum d'un partit (possessió, xuts, passades, entrades...): equip, nom, valor."""
    out = []
    for t in (data.get("boxscore") or {}).get("teams", []):
        team = _canon((t.get("team") or {}).get("displayName", ""))
        if not team:
            continue
        for st in t.get("statistics", []):
            raw = str(st.get("displayValue", st.get("value", ""))).replace("%", "").replace(",", ".").strip()
            try:
                val = float(raw)
            except ValueError:
                continue
            out.append({"team": team, "stat": st.get("name") or st.get("label"), "value": val})
    return out


def update_team_stats(cache: Path, events: pd.DataFrame, fetch: Fetch = http_get, limit: int = 400,
                      goals_cache: Path | None = None, results: pd.DataFrame | None = None) -> pd.DataFrame:
    """Estadístiques d'equip de cada partit jugat (una petició per partit que encara no tinguem).

    `events` té event_id, fixture_id i date (les convocatòries ja descarregades)."""
    cache = Path(cache)
    cols = ["event_id", "fixture_id", "date", "team", "stat", "value"]
    df = pd.read_csv(cache, dtype={"event_id": str}) if cache.exists() else pd.DataFrame(columns=cols)
    have = set(df.event_id.astype(str))
    gcols = ["event_id", "fixture_id", "team", "minute", "extra", "own_goal", "penalty", "player"]
    gdf = None
    if goals_cache is not None:
        goals_cache = Path(goals_cache)
        gdf = pd.read_csv(goals_cache, dtype={"event_id": str, "player": str}) if goals_cache.exists() else pd.DataFrame(columns=gcols)
        have &= set(gdf.event_id.astype(str))  # també cal tornar-lo a demanar si en falten els gols
    res = results.set_index("fixture_id") if results is not None else None
    todo = events.drop_duplicates("event_id")
    todo = todo[~todo.event_id.astype(str).isin(have)].head(limit)
    rows, grows = [], []
    for e in todo.itertuples():
        try:
            data = fetch(f"esp.1/summary?event={e.event_id}")
            stats = parse_team_stats(data)
        except Exception as exc:  # noqa: BLE001
            log.warning("ESPN estadístiques %s: %s", e.event_id, exc)
            continue
        if gdf is not None and res is not None and e.fixture_id in res.index:
            r = res.loc[e.fixture_id]
            if pd.notna(r.home_goals):
                gl = parse_goal_events(data, r.home, r.away, int(r.home_goals), int(r.away_goals))
                if gl is None:  # no quadra amb el resultat: es marca perquè no es torni a demanar
                    grows.append({"event_id": str(e.event_id), "fixture_id": e.fixture_id, "team": "", "minute": np.nan})
                else:
                    grows += [{"event_id": str(e.event_id), "fixture_id": e.fixture_id, **g} for g in gl]
                    if not gl:  # 0-0: també es marca
                        grows.append({"event_id": str(e.event_id), "fixture_id": e.fixture_id, "team": "", "minute": np.nan})
        if str(e.event_id) in set(df.event_id.astype(str)):
            continue  # les estadístiques ja hi eren
        rows += [{"event_id": str(e.event_id), "fixture_id": e.fixture_id, "date": e.date, **r} for r in stats]
        if not stats:  # partit sense estadístiques: es marca perquè no es torni a demanar
            rows.append({"event_id": str(e.event_id), "fixture_id": e.fixture_id, "date": e.date, "team": "", "stat": "", "value": np.nan})
    if rows:
        df = pd.concat([df, pd.DataFrame(rows, columns=cols)], ignore_index=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, index=False)
    if gdf is not None and grows:
        gdf = pd.concat([gdf, pd.DataFrame(grows, columns=gcols)], ignore_index=True)
        goals_cache.parent.mkdir(parents=True, exist_ok=True)
        gdf.to_csv(goals_cache, index=False)
    return df


def parse_roster(data: dict) -> list[dict]:
    """Plantilla d'un equip (llista d'ESPN): nom, dorsal, posició, edat, alçada, pes i nacionalitat.
    Accepta la llista plana (futbol) i la llista agrupada per posicions ({"items": [...]})."""
    raw = data.get("athletes", [])
    flat = []
    for a in raw:
        flat += a["items"] if isinstance(a, dict) and "items" in a else [a]
    out = []
    for a in flat:
        if not isinstance(a, dict) or not a.get("displayName"):
            continue
        pos = a.get("position") or {}
        flag = a.get("flag") or {}
        out.append({"id": str(a.get("id")), "name": a.get("displayName"), "short": a.get("shortName"),
                    "number": a.get("jersey"), "pos": pos.get("abbreviation"), "pos_name": pos.get("displayName"),
                    "age": a.get("age"), "height": a.get("displayHeight"), "weight": a.get("displayWeight"),
                    "nationality": a.get("citizenship") or flag.get("alt"), "birth": (a.get("dateOfBirth") or "")[:10]})
    return out


def update_rosters(path: Path, team_ids: dict[str, str], now: pd.Timestamp, fetch: Fetch = http_get,
                   max_age_days: int = 7) -> dict:
    """Plantilles de tots els equips (una petició per equip, com a molt un cop per setmana)."""
    path = Path(path)
    cur = json.loads(path.read_text()) if path.exists() else {}
    fetched = pd.Timestamp(cur.get("fetched_utc")) if cur.get("fetched_utc") else None
    if fetched is not None and now - fetched < pd.Timedelta(days=max_age_days) and set(team_ids) <= set(cur.get("teams", {})):
        return cur
    teams = dict(cur.get("teams", {}))
    for team, tid in team_ids.items():
        try:
            players = parse_roster(fetch(f"esp.1/teams/{tid}/roster"))
        except Exception as exc:  # noqa: BLE001
            log.warning("ESPN plantilla %s: %s", team, exc)
            continue
        if players:
            teams[team] = players
    out = {"fetched_utc": now.isoformat(), "teams": teams}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out
