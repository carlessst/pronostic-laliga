"""Prediccions immutables i versionades."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .markets import adjust_grid, derive_markets
from .models.adjusted import EFFECTS, AdjustedDCModel
from .models.dixon_coles import DixonColesModel
from .models.elo import EloModel

MODEL_VERSION = "dc-1.8"  # 1.8: ajust d'empats + barreja amb l'Elo; 1.7: xG que falta omplert amb xG aproximat dels xuts; 1.2: xG; 1.3: context; 1.4: baixes per qualitat; 1.5: efectes estimats alhora que la força dels equips
DEFAULT_DIR = Path("data/predictions")


def data_version(matches: pd.DataFrame, now: pd.Timestamp) -> str:
    ko = pd.to_datetime(matches.kickoff_utc, utc=True)
    p = matches[(matches.status == "played") & (ko < now)]
    key = p[["fixture_id", "home_goals", "away_goals"]].astype(str).sort_values("fixture_id")
    return hashlib.sha256(key.to_csv(index=False).encode()).hexdigest()[:16]


def quality(n_home: int, n_away: int, home: str, away: str) -> dict:
    reasons = [f"{t}: només {n} partits recents a Primera" for t, n in ((home, n_home), (away, n_away)) if n < 20]
    low = min(n_home, n_away)
    tier = "alta" if low >= 20 else "mitjana" if low >= 5 else "baixa"
    return {"tier": tier, "reasons": reasons}


def _context(fid: str, features, names, model) -> dict | None:
    if features is None or fid not in features.index:
        return None
    x = features.loc[fid]
    nm = (names or {}).get(fid, {})
    out = {"applied": model is not None,
           "source": "FútbolFantasy",
           "home": {"absent": nm.get("home", []), "att_abs": float(x.h_att), "def_abs": float(x.h_def),
                    "rest_days": float(x.get("h_rest", 99)),
                    "short_rest": bool(x.h_short), "load": float(x.h_load)},
           "away": {"absent": nm.get("away", []), "att_abs": float(x.a_att), "def_abs": float(x.a_def),
                    "rest_days": float(x.get("a_rest", 99)),
                    "short_rest": bool(x.a_short), "load": float(x.a_load)}}
    if model is not None:
        out["effects"] = dict(zip(EFFECTS, map(float, model.beta)))
    return out


def load_versions(fixture_id: str, out_dir: Path = DEFAULT_DIR) -> list[dict]:
    d = Path(out_dir) / fixture_id
    if not d.exists():
        return []
    vs = [json.loads(p.read_text()) for p in d.glob("*.json")]
    return sorted(vs, key=lambda v: v["generated_at"])


def official_prediction(fixture_id: str, kickoff_utc, out_dir: Path = DEFAULT_DIR) -> dict | None:
    """Última versió generada com a molt a T−24 h; si no n'hi ha, la primera."""
    vs = [v for v in load_versions(fixture_id, out_dir) if v.get("stage") != "onze"]
    if not vs:
        return None
    cutoff = pd.Timestamp(kickoff_utc) - pd.Timedelta(hours=24)
    before = [v for v in vs if pd.Timestamp(v["generated_at"]) <= cutoff]
    return before[-1] if before else vs[0]


def lineup_prediction(fixture_id: str, kickoff_utc, out_dir: Path = DEFAULT_DIR) -> dict | None:
    """Última versió calculada amb l'onze confirmat, abans del xiulet inicial."""
    ko = pd.Timestamp(kickoff_utc)
    vs = [v for v in load_versions(fixture_id, out_dir) if v.get("stage") == "onze" and pd.Timestamp(v["generated_at"]) < ko]
    return vs[-1] if vs else None


def closing_prediction(fixture_id: str, kickoff_utc, out_dir: Path = DEFAULT_DIR) -> dict | None:
    ko = pd.Timestamp(kickoff_utc)
    before = [v for v in load_versions(fixture_id, out_dir) if pd.Timestamp(v["generated_at"]) < ko]
    return before[-1] if before else None


def combined_grid(grid: np.ndarray, elo, home: str, away: str, draw_boost: float, elo_weight: float):
    """Graella final: Dixon–Coles amb l'ajust dels empats, barrejada amb l'Elo (paràmetres triats a validació).
    Torna també les probabilitats de cada component, per poder-les mostrar."""
    g = np.asarray(grid, dtype=float)
    i, j = np.indices(g.shape)
    p_dc = [float(g[i > j].sum()), float(g[i == j].sum()), float(g[i < j].sum())]
    g1 = adjust_grid(g, draw_boost=draw_boost)
    p1 = np.array([g1[i > j].sum(), g1[i == j].sum(), g1[i < j].sum()])
    parts = {"dixon_coles": p_dc, "elo": None, "draw_boost": draw_boost, "elo_weight": elo_weight}
    if elo is not None and elo_weight < 1:
        fe = elo.predict(home, away)
        pe = np.array([fe.p_home, fe.p_draw, fe.p_away])
        parts["elo"] = pe.round(6).tolist()
        g1 = adjust_grid(g1, target_1x2=tuple(elo_weight * p1 + (1 - elo_weight) * pe))
    return g1, parts


def generate(matches: pd.DataFrame, now: pd.Timestamp, horizon_days: int = 7,
             out_dir: Path = DEFAULT_DIR, half_life_days: float = 365, xg_weight: float = 0.0,
             features: pd.DataFrame | None = None, use_context: str | bool = False,
             absent_names: dict | None = None, draw_boost: float = 0.0, elo_weight: float = 1.0) -> list[Path]:
    out_dir = Path(out_dir)
    ko = pd.to_datetime(matches.kickoff_utc, utc=True)
    up = matches[(matches.status == "scheduled") & (ko > now) & (ko <= now + pd.Timedelta(days=horizon_days))]
    if not len(up):
        return []
    if use_context and features is not None:
        model = AdjustedDCModel(features=features, use=use_context, half_life_days=half_life_days, xg_weight=xg_weight)
    else:
        model = DixonColesModel(half_life_days=half_life_days, xg_weight=xg_weight)
    model.fit(matches, now)
    elo = None
    if elo_weight < 1:
        elo = EloModel()
        elo.fit(matches, now)
    version = (f"{MODEL_VERSION}-hl{int(half_life_days)}-xg{xg_weight:g}-d{draw_boost:g}-e{elo_weight:g}"
               + (f"-{use_context}" if use_context else ""))
    dv = data_version(matches, now)
    if features is not None and len(features):
        ctx_rows = features.reindex(up.fixture_id)
        dv = hashlib.sha256((dv + ctx_rows.round(3).to_csv()).encode()).hexdigest()[:16]
    written = []
    for r in up.assign(kickoff_utc=ko[up.index]).itertuples(index=False):
        kickoff = r.kickoff_utc.isoformat()
        prev = [v for v in load_versions(r.fixture_id, out_dir) if v.get("stage") != "onze"]
        if prev and (prev[-1]["data_version"], prev[-1]["model_version"], prev[-1]["kickoff_utc"]) == (dv, version, kickoff):
            continue
        f = (model.predict(r.home, r.away, fixture_id=r.fixture_id) if use_context and features is not None
             else model.predict(r.home, r.away))
        grid, parts = combined_grid(f.grid, elo, r.home, r.away, draw_boost, elo_weight)
        (ah, dh), (aa, da) = model.team_params(r.home), model.team_params(r.away)
        doc = {
            "fixture_id": r.fixture_id, "season": r.season, "home": r.home, "away": r.away,
            "kickoff_utc": kickoff, "generated_at": now.isoformat(), "cutoff": now.isoformat(),
            "horizon_hours": round((r.kickoff_utc - now).total_seconds() / 3600, 1),
            "model_version": version, "data_version": dv,
            "lam_home": f.lam_home, "lam_away": f.lam_away, "rho": model.rho,
            "markets": derive_markets(grid, f.lam_home, f.lam_away),
            "grid": np.round(grid, 6).tolist(),
            "components": parts,
            "factors": {"mu": model.mu, "home_adv": model.home_adv, "rho": model.rho,
                        "half_life_days": half_life_days, "xg_weight": xg_weight,
                        "draw_boost": draw_boost, "elo_weight": elo_weight,
                        "attack_home": ah, "defense_home": dh,
                        "attack_away": aa, "defense_away": da,
                        "n_home": model.n_matches.get(r.home, 0), "n_away": model.n_matches.get(r.away, 0)},
            "quality": quality(model.n_matches.get(r.home, 0), model.n_matches.get(r.away, 0), r.home, r.away),
            "context": _context(r.fixture_id, features, absent_names, model if use_context else None),
        }
        path = out_dir / r.fixture_id / f"{now.strftime('%Y%m%dT%H%M%SZ')}.json"
        if path.exists():  # mai sobreescriure
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, ensure_ascii=False, indent=1))
        written.append(path)
    return written
