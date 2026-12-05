"""Backtest walk-forward sense data leakage."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

from .markets import combine_1x2
import pandas as pd

from .evaluate import all_metrics, calibration, market_probs
from .models.base import Model, outcome
from .predict import MODEL_VERSION
from .models.baselines import FrequencyModel
from .models.adjusted import AdjustedDCModel
from .models.dixon_coles import DixonColesModel
from .models.elo import EloModel
from .models.poisson import PoissonModel

PARTITIONS = {
    "validation": ("2022-07-01", "2024-07-01"),
    "test": ("2024-07-01", "2026-07-01"),
    "current": ("2026-07-01", "2100-01-01"),
}


def walk_forward(matches: pd.DataFrame, model_factory: Callable[[], Model], start: str, end: str,
                 refit_days: int = 7) -> pd.DataFrame:
    ko = pd.to_datetime(matches.kickoff_utc, utc=True)
    played = matches[(matches.status == "played")].assign(kickoff_utc=ko)
    t, stop = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    rows = []
    while t < stop:
        nxt = t + pd.Timedelta(days=refit_days)
        block = played[(played.kickoff_utc >= t) & (played.kickoff_utc < nxt)]
        if len(block):
            model = model_factory()
            model.fit(matches, t)
            for r in block.itertuples(index=False):
                f = (model.predict(r.home, r.away, fixture_id=r.fixture_id) if getattr(model, "uses_fixture", False)
                     else model.predict(r.home, r.away))
                rows.append({"fixture_id": r.fixture_id, "kickoff_utc": r.kickoff_utc, "as_of": t,
                             "model": model.name, "p_home": f.p_home, "p_draw": f.p_draw, "p_away": f.p_away,
                             "outcome": int(outcome(r.home_goals, r.away_goals))})
        elif played.kickoff_utc.max() < t:
            break
        t = nxt
    return pd.DataFrame(rows)


def market_rows(matches: pd.DataFrame, start: str) -> pd.DataFrame:
    m = matches[(matches.status == "played") & matches.odds_home.notna()].copy()
    m["kickoff_utc"] = pd.to_datetime(m.kickoff_utc, utc=True)
    m = m[m.kickoff_utc >= pd.Timestamp(start, tz="UTC")]
    if not len(m):
        return pd.DataFrame()
    p = market_probs(m.odds_home, m.odds_draw, m.odds_away)
    return pd.DataFrame({"fixture_id": m.fixture_id, "kickoff_utc": m.kickoff_utc, "as_of": m.kickoff_utc,
                         "model": "mercat", "p_home": p[:, 0], "p_draw": p[:, 1], "p_away": p[:, 2],
                         "outcome": outcome(m.home_goals.astype(int), m.away_goals.astype(int))})


def summarize(preds: pd.DataFrame) -> dict:
    out: dict = {}
    ko = pd.to_datetime(preds.kickoff_utc, utc=True)
    for name, g in preds.groupby("model"):
        out[name] = {}
        for part, (a, b) in PARTITIONS.items():
            sel = (ko[g.index] >= pd.Timestamp(a, tz="UTC")) & (ko[g.index] < pd.Timestamp(b, tz="UTC"))
            gg = g[sel.to_numpy()]
            if len(gg):
                out[name][part] = all_metrics(gg[["p_home", "p_draw", "p_away"]].to_numpy(), gg.outcome.to_numpy())
    return out


DRAW_BOOSTS = (0.0, 0.03, 0.06, 0.09)
ELO_WEIGHTS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7)


def _paired(dc: pd.DataFrame, elo: pd.DataFrame) -> pd.DataFrame:
    return dc.merge(elo[["fixture_id", "p_home", "p_draw", "p_away"]], on="fixture_id", how="left", suffixes=("", "_elo"))


def apply_combination(dc: pd.DataFrame, elo: pd.DataFrame, draw_boost: float, elo_weight: float) -> pd.DataFrame:
    """Prediccions de Dixon–Coles amb l'ajust dels empats i barrejades amb l'Elo (model oficial)."""
    x = _paired(dc, elo)
    pe = x[["p_home_elo", "p_draw_elo", "p_away_elo"]].to_numpy()
    has = ~np.isnan(pe).any(axis=1)
    p = combine_1x2(x[["p_home", "p_draw", "p_away"]].to_numpy(), np.where(has[:, None], pe, x[["p_home", "p_draw", "p_away"]].to_numpy()),
                    draw_boost, elo_weight)
    out = dc.copy()
    out[["p_home", "p_draw", "p_away"]] = p
    return out.assign(model="dixon-coles")


def combine_search(dc: pd.DataFrame, elo: pd.DataFrame) -> tuple[float, float, dict]:
    """Tria l'ajust dels empats i el pes de Dixon–Coles (enfront de l'Elo) amb la menor sorpresa a validació."""
    ll = {}
    for b in DRAW_BOOSTS:
        for w in ELO_WEIGHTS:
            s = summarize(apply_combination(dc, elo, b, w))["dixon-coles"]
            ll[(b, w)] = s.get("validation", {}).get("log_loss", np.inf)
    best = min(ll, key=lambda k: (round(ll[k], 6), -k[1], k[0]))  # empat: el més simple
    return best[0], best[1], {f"empats +{b:g}, Dixon–Coles {w:g}": float(v) for (b, w), v in ll.items()}


def run_backtest(matches: pd.DataFrame, out_path: Path, start: str = "2022-07-01",
                 half_lives: tuple[int, ...] = (365, 730), xg_weights: tuple[float, ...] = (0.0, 0.5, 0.7, 0.85),
                 features: pd.DataFrame | None = None, xi_features: pd.DataFrame | None = None) -> dict:
    """Ajusta la semivida i el pes de l'xG de Dixon–Coles a validació i avalua tots els models."""
    end = "2100-01-01"
    preds = [walk_forward(matches, f, start, end) for f in (FrequencyModel, EloModel, PoissonModel)]
    dc_runs = {(hl, w): walk_forward(matches, lambda hl=hl, w=w: DixonColesModel(half_life_days=hl, xg_weight=w),
                                     start, end)
               for hl in half_lives for w in xg_weights}
    val_ll = {k: summarize(df)["dixon-coles"].get("validation", {}).get("log_loss", np.inf)
              for k, df in dc_runs.items()}
    best = min(val_ll, key=val_ll.get)
    # combinació: ajust dels empats + barreja amb l'Elo, triats a validació (exacte sobre 1X2, sense reentrenar)
    elo_p = preds[1]
    draw_boost, elo_weight, comb_ll = combine_search(dc_runs[best], elo_p)
    preds.append(dc_runs[best].assign(model="dixon-coles-sol"))
    preds.append(apply_combination(dc_runs[best], elo_p, draw_boost, elo_weight))
    use_context, plus_val, variant_ll = False, None, {}
    if features is not None and len(features):
        for use in ("cal", "abs", "both"):
            pv = walk_forward(matches, lambda use=use: AdjustedDCModel(features=features, use=use, half_life_days=best[0],
                                                                        xg_weight=best[1]), start, end)
            pv = pv.assign(model=f"dixon-coles+{use}")
            variant_ll[use] = summarize(pv)[f"dixon-coles+{use}"].get("validation", {}).get("log_loss", np.inf)
            preds.append(pv)
        best_use = min(variant_ll, key=variant_ll.get)
        plus_val = variant_ll[best_use]
        use_context = best_use if plus_val < val_ll[best] else False
    if features is not None and xi_features is not None and len(xi_features):
        # versió «amb l'onze confirmat»: la qualitat habitual que es queda fora de l'onze inicial
        fx = features.copy()
        for c in ("h_att", "a_att", "h_def", "a_def"):
            fx[c] = xi_features[c].reindex(fx.index).fillna(0.0) if c in xi_features else 0.0
        onze = walk_forward(matches, lambda: AdjustedDCModel(features=fx, use="abs", half_life_days=best[0],
                                                             xg_weight=best[1]), start, end)
        preds.append(apply_combination(onze, elo_p, draw_boost, elo_weight).assign(model="dixon-coles+onze"))
    no_xg = min((k for k in dc_runs if k[1] == 0.0), key=val_ll.get, default=None)
    if no_xg is not None and no_xg != best:
        preds.append(dc_runs[no_xg].assign(model="dixon-coles-goals"))
    preds.append(market_rows(matches, start))
    allp = pd.concat([p for p in preds if len(p)], ignore_index=True)
    test = allp[pd.to_datetime(allp.kickoff_utc, utc=True) >= pd.Timestamp(PARTITIONS["test"][0], tz="UTC")]
    dct = test[test.model == "dixon-coles"]
    report = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "model_version": MODEL_VERSION,
        "start": start,
        "best_half_life_days": int(best[0]),
        "best_xg_weight": float(best[1]),
        "best_draw_boost": float(draw_boost),
        "best_elo_weight": float(elo_weight),
        "validation_log_loss_by_combination": comb_ll,
        "use_context": use_context,
        "context_validation_by_variant": {k: float(v) for k, v in variant_ll.items()},
        "context_validation_log_loss": None if plus_val is None else float(plus_val),
        "validation_log_loss_by_half_life": {f"{k[0]} dies, xG {k[1]:g}": float(v) for k, v in val_ll.items()},
        "summary": summarize(allp),
        "calibration_dixon_coles_test": calibration(dct[["p_home", "p_draw", "p_away"]].to_numpy(),
                                                    dct.outcome.to_numpy()) if len(dct) else [],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    allp.to_csv(out_path.with_name("backtest_predictions.csv"), index=False)
    return report
