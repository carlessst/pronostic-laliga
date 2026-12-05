"""Pipeline complet: descarregar → normalitzar → backtest → predir → web.

Ús: python -m predictor.pipeline [--now ISO] [--offline] [--backtest auto|always|never]
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Callable

import pandas as pd

from .backtest import run_backtest
from .quality import Profiles
from .ingest import futbolfantasy
from .crests import http_json, update_crests
from .features import build_features, quality_absences
from .ingest import espn
from .ingest import download
from .ingest.football_data import FIXTURES_URL, RESULTS_URL, parse_fixtures_csv, parse_football_data, season_code
from .ingest.merge import merge_sources
from .ingest.xg import attach_external_xg
from .ingest.openfootball import URL as OF_URL
from .ingest.openfootball import parse_openfootball
from .predict import MODEL_VERSION, generate
from .site.build import build_site

log = logging.getLogger("predictor")
FIRST_SEASON = "2005-06"
OPENFOOTBALL_FIRST = "2012-13"


def season_of(ts: pd.Timestamp) -> str:
    y = ts.year if ts.month >= 7 else ts.year - 1
    return f"{y}-{(y + 1) % 100:02d}"


def seasons_between(first: str, last: str) -> list[str]:
    return [f"{y}-{(y + 1) % 100:02d}" for y in range(int(first[:4]), int(last[:4]) + 1)]


def _fetch(url: str, dest: Path, refresh: bool, downloader: Callable[[str, Path], bool]) -> bool:
    if dest.exists() and not refresh:
        return True
    return downloader(url, dest)


def ingest(data_dir: Path, now: pd.Timestamp, first_season: str, offline: bool,
           downloader: Callable[[str, Path], bool], espn_fetch=None) -> tuple[pd.DataFrame, list[str], dict]:
    raw = data_dir / "raw"
    current = season_of(now)
    seasons = seasons_between(first_season, current)
    recent = set(seasons[-2:])
    ok = {"football-data": True, "openfootball": True}
    frames, errors = [], []
    fixtures_frame = None
    for s in seasons:
        fd = raw / "football-data" / f"SP1_{season_code(s)}.csv"
        if not offline:
            got = _fetch(RESULTS_URL.format(code=season_code(s)), fd, s in recent, downloader)
            if s == current and not got:
                ok["football-data"] = False
        if fd.exists():
            df, err = parse_football_data(fd.read_text(encoding="utf-8", errors="ignore"), s)
            frames.append(df); errors += [f"Football-Data {s}: {e}" for e in err]
        if s >= OPENFOOTBALL_FIRST:
            of = raw / "openfootball" / f"es_{s}.json"
            if not offline:
                got = _fetch(OF_URL.format(season=s), of, s in recent, downloader)
                if s == current and not got:
                    ok["openfootball"] = False
            if of.exists():
                try:
                    df, err = parse_openfootball(json.loads(of.read_text()), s)
                    frames.append(df); errors += [f"openfootball {s}: {e}" for e in err]
                except ValueError as exc:
                    errors.append(f"openfootball {s}: fitxer il·legible ({exc})")
    fx = raw / "football-data" / "fixtures.csv"
    if not offline and not downloader(FIXTURES_URL, fx):
        ok["football-data"] = False
    if fx.exists() and ok["football-data"]:
        fixtures_frame, err = parse_fixtures_csv(fx.read_text(encoding="utf-8", errors="ignore"), current)
        errors += [f"Football-Data fixtures: {e}" for e in err]
        frames.append(fixtures_frame)
        # El calendari d'openfootball pot tenir dates antigues: dins l'horitzó que cobreix
        # fixtures.csv, els partits programats només surten de Football-Data.
        if len(fixtures_frame):
            limit = fixtures_frame.kickoff_utc.max()
            frames = [f[~((f.source == "openfootball") & (f.status == "scheduled") & (f.kickoff_utc <= limit))]
                      if len(f) else f for f in frames]
    if not offline and espn_fetch is not None:
        live = espn.laliga_matches(current, now, espn_fetch)
        if len(live):
            frames.append(live)
            # ESPN té les dates bones: els programats d'openfootball de la temporada actual sobren
            frames = [f[~((f.source == "openfootball") & (f.status == "scheduled") & (f.season == current))]
                      if len(f) else f for f in frames]
    matches, merge_errors = merge_sources(frames)
    matches = attach_external_xg(matches)
    return matches, errors + merge_errors, ok


def context_features(matches: pd.DataFrame, players: pd.DataFrame, injuries: list[dict], other, ext: Path,
                     now: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """Variables de context de cada partit: baixes (pes en atac i defensa) i calendari."""
    known_path = ext / "known_out_history.csv"
    known = pd.read_csv(known_path) if known_path.exists() else pd.DataFrame(columns=["season", "team", "round", "name"])
    known_idx = {k: list(g["name"]) for k, g in known.groupby(["season", "team", "round"])}
    ff = {}
    for r in injuries:
        ff.setdefault(r["team"], []).append(r)
    ko = pd.to_datetime(matches.kickoff_utc, utc=True)
    upcoming = matches[(matches.status == "scheduled") & (ko > now)]
    up_ids = set(upcoming.fixture_id)

    def absent_for(r, team):
        if r.fixture_id in up_ids:
            return [(x["player"], 1.0 - float(x.get("p_play", 0.0))) for x in ff.get(team, [])
                    if float(x.get("p_play", 0.0)) <= 0.5]
        rnd = getattr(r, "round", None)
        if rnd is None or pd.isna(rnd):
            return []
        return [(n, 1.0) for n in known_idx.get((r.season, team, int(rnd)), [])]

    absences = pd.DataFrame(columns=["fixture_id", "side", "att_abs", "def_abs", "detail"])
    if len(players):
        prof = Profiles(players)
        # els partits ja jugats no canvien: es guarden en memòria cau i només es calculen els nous
        cache_path = ext.parent / "processed" / "absences_cache_v2.csv"
        cache = pd.read_csv(cache_path) if cache_path.exists() else pd.DataFrame(columns=["fixture_id", "side", "att_abs", "def_abs", "done"])
        done = set(cache.fixture_id)
        hist = matches[matches.season.isin(set(known.season)) & ~matches.fixture_id.isin(up_ids) & ~matches.fixture_id.isin(done)]
        new_hist = quality_absences(hist, prof, absent_for) if len(hist) else absences
        marker = pd.DataFrame({"fixture_id": list(hist.fixture_id), "side": "none", "att_abs": 0.0, "def_abs": 0.0})
        cache = pd.concat([cache, new_hist.drop(columns=["detail"]), marker], ignore_index=True).drop(columns=["done"], errors="ignore")
        cache.to_csv(cache_path, index=False)
        live = quality_absences(matches[matches.fixture_id.isin(up_ids)], prof, absent_for)
        absences = pd.concat([cache[cache.side != "none"].assign(detail=None), live], ignore_index=True)
    features = build_features(matches, absences, other)
    names = {}
    by_fix = {(r.fixture_id, r.side): r.detail for r in absences.itertuples()}
    for r in upcoming.itertuples():
        names[r.fixture_id] = {}
        for side, team in (("home", r.home), ("away", r.away)):
            q = {d["name"]: d for d in by_fix.get((r.fixture_id, side), [])}
            names[r.fixture_id][side] = sorted(
                [{**x, "ga_share": q.get(x["player"], {}).get("ga_share", 0.0),
                  "starts": q.get(x["player"], {}).get("starts", 0.0)} for x in ff.get(team, [])],
                key=lambda d: -(d["ga_share"] + d["starts"]))
    return features, names


def _needs_backtest(report: Path, now: pd.Timestamp) -> bool:
    if not report.exists():
        return True
    rep = json.loads(report.read_text())
    if rep.get("model_version") != MODEL_VERSION:
        return True
    return now - pd.Timestamp(rep["generated_at"]) > pd.Timedelta(days=7)


def run(data_dir: Path, site_dir: Path, now: pd.Timestamp, first_season: str = FIRST_SEASON,
        offline: bool = False, backtest: bool | None = None,
        downloader: Callable[[str, Path], bool] = download,
        crest_fetch: Callable[[str], dict] = http_json, espn_fetch: Callable[[str], dict] = espn.http_get,
        injuries_fetch: Callable[[str], str] = futbolfantasy.http_text) -> dict:
    data_dir, site_dir = Path(data_dir), Path(site_dir)
    processed = data_dir / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    matches, errors, sources = ingest(data_dir, now, first_season, offline, downloader, espn_fetch)
    if not len(matches):
        raise RuntimeError("No hi ha cap partit disponible: comprova les fonts de dades.")
    matches.to_csv(processed / "matches.csv", index=False)
    if not offline:  # històric ampli (Primera des del 1993, Segona des del 1996) només per al cara a cara
        try:
            from .ingest import h2h_history
            h2h_history.update(data_dir / "raw" / "football-data" / "h2h", data_dir / "external" / "h2h_extra.csv",
                               int(season_of(now)[:4]), downloader, first_model_year=int(first_season[:4]))
        except Exception as exc:  # noqa: BLE001
            log.warning("Històric per al cara a cara no disponible: %s", exc)
    (processed / "errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=1))

    season_teams = matches[matches.season == season_of(now)]
    team_list = sorted(set(season_teams.home) | set(season_teams.away))
    crests_missing: list[str] = []
    if not offline:
        found = update_crests(team_list, processed / "crests.json", crest_fetch)
        crests_missing = [t for t in team_list if t not in found]

    # context: altres competicions (calendari) i convocatòries de la temporada actual (baixes)
    ext = data_dir / "external"
    other_path, lineups_path = ext / "other_competitions.csv", processed / "espn_lineups.csv"
    if not offline:
        espn.update_other_competitions(other_path, now, espn_fetch)
        espn.update_laliga_lineups(lineups_path, season_of(now), now, espn_fetch)
        if lineups_path.exists():  # estadístiques d'equip de cada partit (possessió, passades, entrades...)
            try:
                ev = pd.read_csv(lineups_path, dtype={"event_id": str}, usecols=["event_id", "fixture_id", "date"])
                espn.update_team_stats(processed / "espn_team_stats.csv", ev, espn_fetch,
                                       goals_cache=processed / "espn_goals.csv", results=matches)
            except Exception as exc:  # noqa: BLE001
                log.warning("Estadístiques d'equip no disponibles: %s", exc)
        ids_path = processed / "espn_team_ids.json"
        if ids_path.exists():  # plantilles (edat, nacionalitat...), com a molt un cop per setmana
            try:
                espn.update_rosters(processed / "espn_rosters.json", json.loads(ids_path.read_text()), now, espn_fetch)
            except Exception as exc:  # noqa: BLE001
                log.warning("Plantilles no disponibles: %s", exc)
    other = espn.other_matches(pd.read_csv(other_path, dtype=str).fillna("")) if other_path.exists() else None
    lineups = (pd.read_csv(lineups_path, dtype={"event_id": str, "player": str}) if lineups_path.exists()
               else pd.DataFrame())
    # baixes conegudes: històric (Transfermarkt) i, per als pròxims partits, lesionats i sancionats d'ara
    inj_path = processed / "injuries.json"
    if not offline:
        try:
            unknown: list[str] = []
            rows = futbolfantasy.fetch_absences(injuries_fetch, unknown)
            errors += [f"FútbolFantasy: equip desconegut «{u}»" for u in sorted(set(unknown))]
            inj_path.write_text(json.dumps({"fetched_utc": now.isoformat(), "rows": rows}, ensure_ascii=False, indent=1))
            snap = pd.DataFrame(rows).assign(date=now.isoformat())
            hist_path = processed / "injuries_history.csv"
            snap.to_csv(hist_path, mode="a", header=not hist_path.exists(), index=False)
        except Exception as exc:  # noqa: BLE001 - sense baixes d'aquesta execució, la resta continua
            log.warning("Lesionats no disponibles: %s", exc)
            sources["futbolfantasy"] = False
    injuries = json.loads(inj_path.read_text())["rows"] if inj_path.exists() else []
    # previes de FútbolFantasy (alineació probable) dels partits dels pròxims 10 dies
    if not offline:
        try:
            soon = matches[(matches.status == "scheduled")
                           & (pd.to_datetime(matches.kickoff_utc, utc=True, format="mixed") > now)
                           & (pd.to_datetime(matches.kickoff_utc, utc=True, format="mixed") <= now + pd.Timedelta(days=10))]
            wanted = {(r.home, r.away): r.fixture_id for r in soon.itertuples()}
            pages = futbolfantasy.fetch_match_pages(wanted, injuries_fetch) if wanted else {}
            ff_path = processed / "ff_lineups.json"
            ff = json.loads(ff_path.read_text()) if ff_path.exists() else {}
            upcoming = set(wanted.values())
            ff = {k: v for k, v in ff.items() if k in upcoming}  # només partits que encara no s'han jugat
            for fid, html_text in pages.items():
                lu = futbolfantasy.parse_lineup(html_text)
                if lu:
                    ff[fid] = {"fetched_utc": now.isoformat(), **lu}
            ff_path.write_text(json.dumps(ff, ensure_ascii=False, indent=1))
            # arxiu: l'última alineació probable de cada partit abans de jugar-se (per comprovar més endavant
            # si l'alineació probable millora el model); una entrada per partit, no s'esborra mai
            arch_path = processed / "ff_archive.json"
            arch = json.loads(arch_path.read_text()) if arch_path.exists() else {}
            arch.update(ff)
            arch_path.write_text(json.dumps(arch, ensure_ascii=False, separators=(",", ":")))
            log.info("FútbolFantasy: %d previes, %d amb onze probable", len(pages), len(ff))
        except Exception as exc:  # noqa: BLE001
            log.warning("Previes de FútbolFantasy no disponibles: %s", exc)
    hist_players = ext / "espn_players.csv.gz"
    players = pd.concat([pd.read_csv(hist_players, dtype={"event_id": str, "player": str}) if hist_players.exists()
                         else pd.DataFrame(), lineups], ignore_index=True)
    features, absent_names = context_features(matches, players, injuries, other, ext, now)
    features.to_csv(processed / "context.csv", index_label="fixture_id")
    (processed / "errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=1))

    report_path = data_dir / "reports" / "backtest.json"
    if backtest is True or (backtest is None and _needs_backtest(report_path, now)):
        log.info("Executant backtest…")
        from .lineup_job import xi_history
        xi = xi_history(data_dir, players, Profiles(players)) if len(players) else None
        run_backtest(matches, report_path, features=features, xi_features=xi)
    half_life, xg_weight, use_context, draw_boost, elo_weight = 365, 0.0, False, 0.0, 1.0
    if report_path.exists():
        rep = json.loads(report_path.read_text())
        half_life, xg_weight = rep.get("best_half_life_days", 365), rep.get("best_xg_weight", 0.0)
        draw_boost, elo_weight = rep.get("best_draw_boost", 0.0), rep.get("best_elo_weight", 1.0)
        use_context = rep.get("use_context", False)

    written = generate(matches, now, out_dir=data_dir / "predictions", half_life_days=half_life,
                       xg_weight=xg_weight, features=features, use_context=use_context,
                       absent_names=absent_names, draw_boost=draw_boost, elo_weight=elo_weight)
    status = {"last_success_utc": now.isoformat(), "sources": sources, "n_matches": int(len(matches)),
              "n_errors": len(errors), "new_predictions": len(written), "half_life_days": half_life, "xg_weight": xg_weight, "use_context": use_context,
              "draw_boost": draw_boost, "elo_weight": elo_weight,
              "crests_missing": crests_missing}
    from .integrity import run_checks
    integ = run_checks(data_dir, now, season_of(now))
    status["integrity"] = {"errors": integ["n_errors"], "warnings": integ["n_warnings"]}
    (processed / "status.json").write_text(json.dumps(status, indent=1))
    build_site(data_dir, site_dir, now)
    log.info("Fet: %d partits, %d prediccions noves, %d avisos", len(matches), len(written), len(errors))
    return status


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--now", help="Instant de càlcul (ISO, UTC). Per defecte, ara.")
    ap.add_argument("--offline", action="store_true", help="No descarregar res; usar data/raw.")
    ap.add_argument("--backtest", choices=["auto", "always", "never"], default="auto")
    ap.add_argument("--data", default="data")
    ap.add_argument("--site", default="_site")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    now = pd.Timestamp(a.now) if a.now else pd.Timestamp.now(tz="UTC").floor("min")
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    bt = {"auto": None, "always": True, "never": False}[a.backtest]
    run(Path(a.data), Path(a.site), now, offline=a.offline, backtest=bt)


if __name__ == "__main__":
    main()
