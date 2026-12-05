"""Predicció amb l'onze confirmat. S'executa cada 15 minuts (workflow «Onze confirmat»): si un partit
comença en menys de 75 minuts i ESPN ja ha publicat els onzes, es calcula una versió nova de la
predicció (stage = "onze") tenint en compte la qualitat habitual que es queda fora de l'onze.
La predicció oficial (24 h abans) no canvia."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .features import build_features
from .ingest import espn
from .lineup import lineup_features, xi_missing
from .markets import derive_markets
from .models.adjusted import AdjustedDCModel
from .models.elo import EloModel
from .predict import combined_grid
from .predict import MODEL_VERSION, load_versions
from .quality import Profiles

log = logging.getLogger("predictor.onze")


def xi_history(data_dir: Path, players: pd.DataFrame, prof: Profiles) -> pd.DataFrame:
    """Qualitat fora de l'onze de tots els partits jugats (es calcula una vegada i es va ampliant)."""
    path = data_dir / "processed" / "xi_history_v2.csv"
    old = pd.read_csv(path, index_col=0) if path.exists() else pd.DataFrame()
    todo = set(players.fixture_id) - set(old.index)
    if todo:
        new = lineup_features(players, prof, todo)
        old = pd.concat([old, new])
        old.to_csv(path)
    return old


def find_event(home: str, away: str, kickoff: pd.Timestamp, fetch) -> str | None:
    data = fetch(f"esp.1/scoreboard?dates={kickoff.tz_convert('Europe/Madrid').strftime('%Y%m%d')}")
    for e in espn._events(data):
        if espn._canon(e["home"]) == home and espn._canon(e["away"]) == away:
            return e["event_id"]
    return None


def lineup_from_summary(data: dict) -> dict[str, dict]:
    """equip -> {formation, players: [{name, number, pos, starter}]}"""
    out = {}
    for r in data.get("rosters", []):
        team = espn._canon(r.get("team", {}).get("displayName", ""))
        if not team:
            continue
        pl = [{"id": str(p.get("athlete", {}).get("id")), "name": p.get("athlete", {}).get("displayName"), "short": p.get("athlete", {}).get("shortName")
               or p.get("athlete", {}).get("displayName"), "number": p.get("jersey"),
               "pos": (p.get("position") or {}).get("abbreviation", ""), "starter": bool(p.get("starter"))}
              for p in r.get("roster", [])]
        out[team] = {"formation": r.get("formation"), "players": pl}
    return out


def run(data_dir: Path, now: pd.Timestamp, fetch=espn.http_get, window_min: int = 75) -> list[Path]:
    m = pd.read_csv(data_dir / "processed" / "matches.csv")
    m["kickoff_utc"] = pd.to_datetime(m.kickoff_utc, utc=True, format="mixed")
    soon = m[(m.status == "scheduled") & (m.kickoff_utc > now) & (m.kickoff_utc <= now + pd.Timedelta(minutes=window_min))]
    if not len(soon):
        log.info("Cap partit en els pròxims %d minuts", window_min)
        return []
    status = json.loads((data_dir / "processed" / "status.json").read_text())
    hist = data_dir / "external" / "espn_players.csv.gz"
    cur = data_dir / "processed" / "espn_lineups.csv"
    frames = [pd.read_csv(p, dtype={"event_id": str, "player": str}) for p in (hist, cur) if p.exists()]
    players = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["event_id", "fixture_id", "date", "team", "player", "name", "status", "pos", "goals", "assists"])
    prof = Profiles(players)
    xi_hist = xi_history(data_dir, players, prof)
    written = []
    for r in soon.itertuples():
        pred_dir = data_dir / "predictions" / r.fixture_id
        if any(v.get("stage") == "onze" for v in load_versions(r.fixture_id, data_dir / "predictions")):
            continue
        eid = find_event(r.home, r.away, r.kickoff_utc, fetch)
        if not eid:
            continue
        lu = lineup_from_summary(fetch(f"esp.1/summary?event={eid}"))
        xi = {t: [p["name"] for p in d["players"] if p["starter"]] for t, d in lu.items()}
        if len(xi.get(r.home, [])) != 11 or len(xi.get(r.away, [])) != 11:
            log.info("%s: onzes encara no publicats", r.fixture_id)
            continue
        h_att, h_def = xi_missing(prof.at(r.home, r.kickoff_utc), xi[r.home])
        a_att, a_def = xi_missing(prof.at(r.away, r.kickoff_utc), xi[r.away])
        feats = build_features(m).assign(h_att=0.0, a_att=0.0, h_def=0.0, a_def=0.0)
        for c in ("h_att", "a_att", "h_def", "a_def"):
            feats[c] = xi_hist[c].reindex(feats.index).fillna(0.0) if c in xi_hist else 0.0
        feats.loc[r.fixture_id, ["h_att", "a_att", "h_def", "a_def"]] = [h_att, a_att, h_def, a_def]
        model = AdjustedDCModel(features=feats, use="abs", half_life_days=status.get("half_life_days", 365),
                                xg_weight=status.get("xg_weight", 0.0))
        model.fit(m, now)
        f = model.predict(r.home, r.away, fixture_id=r.fixture_id)
        elo = None
        if status.get("elo_weight", 1.0) < 1:
            elo = EloModel()
            elo.fit(m, now)
        grid, parts = combined_grid(f.grid, elo, r.home, r.away, status.get("draw_boost", 0.0), status.get("elo_weight", 1.0))
        doc = {"fixture_id": r.fixture_id, "season": r.season, "home": r.home, "away": r.away,
               "kickoff_utc": r.kickoff_utc.isoformat(), "generated_at": now.isoformat(), "cutoff": now.isoformat(),
               "stage": "onze", "horizon_hours": round((r.kickoff_utc - now).total_seconds() / 3600, 2),
               "model_version": f"{MODEL_VERSION}-onze", "data_version": "onze",
               "lam_home": f.lam_home, "lam_away": f.lam_away, "rho": model.rho,
               "markets": derive_markets(grid, f.lam_home, f.lam_away), "grid": np.round(grid, 6).tolist(),
               "components": parts,
               "quality": {"tier": "alta", "reasons": ["Calculada amb els onzes inicials confirmats"]},
               "lineups": {r.home: lu[r.home], r.away: lu[r.away]},
               "xi_missing": {"home": {"att": h_att, "def": h_def}, "away": {"att": a_att, "def": a_def}}}
        path = pred_dir / f"{now.strftime('%Y%m%dT%H%M%SZ')}_onze.json"
        pred_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, ensure_ascii=False, indent=1))
        written.append(path)
        log.info("%s: predicció amb onze desada", r.fixture_id)
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--now")
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    now = pd.Timestamp(a.now) if a.now else pd.Timestamp.now(tz="UTC").floor("min")
    now = now.tz_localize("UTC") if now.tzinfo is None else now
    written = run(Path(a.data), now)
    Path("onze_written.txt").write_text(str(len(written)))


if __name__ == "__main__":
    main()
