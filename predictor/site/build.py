"""Construeix la web estàtica a partir de data/."""
from __future__ import annotations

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

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES, STATIC = ROOT / "site" / "templates", ROOT / "site" / "static"

MODEL_NAMES = {"dixon-coles": "Dixon–Coles (principal)", "dixon-coles-goals": "Dixon–Coles només amb gols", "dixon-coles-plus": "Dixon–Coles + baixes i calendari", "dixon-coles+abs": "Dixon–Coles + baixes", "dixon-coles+cal": "Dixon–Coles + calendari", "dixon-coles+both": "Dixon–Coles + baixes i calendari", "dixon-coles+onze": "Dixon–Coles amb l'onze confirmat", "poisson": "Poisson", "elo": "Elo",
               "frequencies": "Freqüències de la lliga", "mercat": "Mercat (quotes sense marge)"}
PART_NAMES = {"validation": "Validació 2022/23–2023/24", "test": "Test 2024/25–2025/26",
              "current": "Temporada actual (simulada)"}


def _env() -> Environment:
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=select_autoescape(["html"]),
                      trim_blocks=True, lstrip_blocks=True)
    env.filters.update(prob=fmt.prob, de=fmt.de, pct=fmt.pct, num=fmt.num, day=fmt.day, hour=fmt.hour, dt=fmt.datetime_ca, slug=slugify)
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


def standings(m: pd.DataFrame, season: str, now: pd.Timestamp) -> list[dict]:
    s = m[(m.season == season)]
    teams = sorted(set(s.home) | set(s.away))
    tab = {t: dict(team=t, pj=0, g=0, e=0, p=0, gf=0, gc=0, pts=0) for t in teams}
    for r in s[(s.status == "played") & (s.kickoff_utc < now)].itertuples():
        hg, ag = int(r.home_goals), int(r.away_goals)
        for t, f, c in ((r.home, hg, ag), (r.away, ag, hg)):
            row = tab[t]
            row["pj"] += 1; row["gf"] += f; row["gc"] += c
            k = "g" if f > c else "e" if f == c else "p"
            row[k] += 1
            row["pts"] += {"g": 3, "e": 1, "p": 0}[k]
    rows = list(tab.values())
    for r in rows:
        r["dg"] = r["gf"] - r["gc"]
    return sorted(rows, key=lambda r: (-r["pts"], -r["dg"], -r["gf"], r["team"]))


def form(m: pd.DataFrame, team: str, now: pd.Timestamp, n: int = 5) -> list[dict]:
    p = m[(m.status == "played") & (m.kickoff_utc < now) & ((m.home == team) | (m.away == team))].tail(n)
    out = []
    for r in p.itertuples():
        home = r.home == team
        f, c = (int(r.home_goals), int(r.away_goals)) if home else (int(r.away_goals), int(r.home_goals))
        out.append({"res": "V" if f > c else "E" if f == c else "D", "score": f"{f}-{c}",
                    "rival": r.away if home else r.home, "home": home, "kickoff": r.kickoff_utc})
    return out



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

    common = dict(now=now, season=season, status=status,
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
    recent = [card(r) for r in m[(m.status == "played") & (m.kickoff_utc < now) & (m.season == season)]
              .tail(10).iloc[::-1].itertuples()]
    later = m[(m.status == "scheduled") & (m.kickoff_utc > now + pd.Timedelta(days=7))].head(1)
    render("index.html", "index.html", days=dict(days), recent=recent,
           next_after=later.kickoff_utc.iloc[0] if len(later) else None)

    table = standings(m, season, now)
    for row in table:
        row["elo"] = elo.ratings.get(row["team"])

    for fid, r in match_rows.items():
        all_versions = load_versions(fid, pred_dir)
        versions = [v for v in all_versions if v.get("stage") != "onze"] or all_versions
        off = official_prediction(fid, r.kickoff_utc, pred_dir)
        onze = lineup_prediction(fid, r.kickoff_utc, pred_dir)
        latest = versions[-1]
        shown = latest
        shown = shown or latest
        render("match.html", f"partit/{fid}.html", r=r, versions=versions, pred=shown, official=off, onze=onze,
               played=r.status == "played", score=card(r)["score"], outcome=card(r)["outcome"],
               form_home=form(m, r.home, r.kickoff_utc), form_away=form(m, r.away, r.kickoff_utc),
               elo_chart=charts.line_chart({r.home: elo_hist.get(r.home, [])[-40:],
                                            r.away: elo_hist.get(r.away, [])[-40:]}))

    for row in table:
        t = row["team"]
        tm = m[(m.season == season) & ((m.home == t) | (m.away == t))]
        render("team.html", f"equip/{slugify(t)}.html", team=t, row=row, form=form(m, t, now, 10),
               fixtures=[card(r) for r in tm.itertuples()],
               elo_chart=charts.line_chart({t: elo_hist.get(t, [])[-76:]}), elo=elo.ratings.get(t))

    track = track_record(m, pred_dir, now)
    track_onze = track_record(m, pred_dir, now, pick=lineup_prediction)
    render("track.html", "encerts.html", track=track, track_onze=track_onze)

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

    xtable = expected_points(m, season, now, probs_for)
    projection = simulate_season(m, dc, season, now, n=10000) if dc.attack else []
    n = len(table)
    zones = {}
    for i, row in enumerate(table, start=1):
        zones[row["team"]] = "ucl" if i <= 4 else "uel" if i == 5 else "uecl" if i == 6 else "rel" if i > n - 3 else ""
    render("standings.html", "classificacio.html", table=table, xtable=xtable, projection=projection,
           n_teams=n, zones=zones)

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

    render("performance.html", "rendiment.html", backtest=backtest, live=track["metrics"],
           calib=charts.calibration_plot(backtest["calibration_dixon_coles_test"]) if backtest and backtest.get("calibration_dixon_coles_test") else None)
    render("methodology.html", "metodologia.html")
