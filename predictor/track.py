"""Historial d'encerts i errors de les prediccions publicades."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import all_metrics
from .models.base import outcome
from .predict import official_prediction

BUCKETS = [(0.0, 0.4, "Menys del 40 %"), (0.4, 0.5, "40–50 %"), (0.5, 0.6, "50–60 %"),
           (0.6, 0.7, "60–70 %"), (0.7, 1.01, "70 % o més")]
LABELS = ("1", "X", "2")
# mercats de sí/no: clau a `markets`, nom, i funció que diu si ha passat
MARKETS = [
    ("p_1x", "Doble oportunitat 1X", lambda h, a: h >= a),
    ("p_x2", "Doble oportunitat X2", lambda h, a: h <= a),
    ("btts", "Marquen tots dos", lambda h, a: h > 0 and a > 0),
    ("over_1.5", "Més d'1,5 gols", lambda h, a: h + a > 1.5),
    ("over_2.5", "Més de 2,5 gols", lambda h, a: h + a > 2.5),
    ("over_3.5", "Més de 3,5 gols", lambda h, a: h + a > 3.5),
]


def track_record(matches: pd.DataFrame, pred_dir: Path, now: pd.Timestamp, pick=official_prediction) -> dict:
    """Només compten partits jugats amb una predicció oficial generada abans del xiulet inicial."""
    ko = pd.to_datetime(matches.kickoff_utc, utc=True)
    played = matches[(matches.status == "played") & (ko < now)].assign(kickoff_utc=ko)
    rows = []
    for r in played.sort_values("kickoff_utc").itertuples():
        off = pick(r.fixture_id, r.kickoff_utc, pred_dir)
        if not off or pd.Timestamp(off["generated_at"]) >= r.kickoff_utc:
            continue
        mk = off["markets"]
        p = np.array([mk["p_home"], mk["p_draw"], mk["p_away"]])
        y = int(outcome(int(r.home_goals), int(r.away_goals)))
        fav = int(np.argmax(p))
        hg, ag = int(r.home_goals), int(r.away_goals)
        mres = {}
        for key, _, happened in MARKETS:
            if key in mk:
                mres[key] = (float(mk[key]), bool(happened(hg, ag)))
        top = (mk.get("top_scores") or [{}])[0]
        mres["exact"] = (float(top.get("p", 0.0)), top.get("score") == f"{hg}-{ag}")
        rows.append({"markets": mres, "btts_hit": _hit(mres.get("btts")), "o25_hit": _hit(mres.get("over_2.5")),
                     "p_btts": mres.get("btts", (None,))[0], "p_o25": mres.get("over_2.5", (None,))[0],
                     "fid": r.fixture_id, "kickoff": r.kickoff_utc, "home": r.home, "away": r.away,
                     "score": f"{int(r.home_goals)}-{int(r.away_goals)}", "p": p.tolist(), "fav": LABELS[fav],
                     "fav_p": float(p[fav]), "result": LABELS[y], "p_result": float(p[y]), "hit": fav == y,
                     "generated_at": off["generated_at"]})
    n = len(rows)
    out = {"n": n, "hits": sum(r["hit"] for r in rows), "rows": rows[::-1]}
    out["misses"] = n - out["hits"]
    out["markets"] = _market_summary(rows)
    if n:
        q = np.array([r["fav_p"] for r in rows])
        h = sum(r["hit"] for r in rows)
        out["markets"].insert(0, {"key": "1x2", "name": "Resultat (el favorit guanya)", "n": n, "hits": h, "rate": h / n,
                                  "mean_p": float(q.mean()), "freq": None, "brier": None, **_expected(q, h)})
    if not n:
        out.update(hit_rate=None, mean_fav_prob=None, buckets=[], metrics=None, since=None)
        return out
    fav_p = np.array([r["fav_p"] for r in rows])
    hits = np.array([r["hit"] for r in rows])
    out.update(hit_rate=float(hits.mean()), mean_fav_prob=float(fav_p.mean()), since=rows[0]["kickoff"],
               metrics=all_metrics(np.array([r["p"] for r in rows]),
                                   np.array([LABELS.index(r["result"]) for r in rows])))
    out["buckets"] = []
    for lo, hi, label in BUCKETS:
        sel = (fav_p >= lo) & (fav_p < hi)
        k = int(sel.sum())
        out["buckets"].append({"label": label, "n": k, "hits": int(hits[sel].sum()),
                               "mean_p": float(fav_p[sel].mean()) if k else None,
                               "rate": float(hits[sel].mean()) if k else None})
    return out


def _hit(x):
    """Encert d'un mercat de sí/no: el pronòstic és «sí» si la probabilitat passa del 50 %."""
    if x is None:
        return None
    p, happened = x
    return (p > 0.5) == happened


def _market_summary(rows: list[dict]) -> list[dict]:
    out = []
    for key, name in [(k, n) for k, n, _ in MARKETS] + [("exact", "Marcador exacte (el més probable)")]:
        xs = [r["markets"][key] for r in rows if key in r["markets"]]
        if not xs:
            continue
        p = np.array([a for a, _ in xs]); y = np.array([b for _, b in xs], dtype=float)
        hits = int(y.sum()) if key == "exact" else int(((p > 0.5) == (y == 1)).sum())
        # probabilitat d'encertar cada pronòstic segons el mateix model: la de l'opció triada
        q = p if key == "exact" else np.maximum(p, 1 - p)
        out.append({"key": key, "name": name, "n": len(xs), "hits": hits, "rate": hits / len(xs),
                    "mean_p": float(p.mean()), "freq": float(y.mean()), "brier": float(((p - y) ** 2).mean()),
                    **_expected(q, hits)})
    return out


def _expected(q: np.ndarray, hits: int) -> dict:
    """Encerts que el model esperava (suma de probabilitats) i el marge normal per atzar.

    El nombre d'encerts segueix una distribució de Poisson binomial (cada partit amb la seva probabilitat): es
    calcula exactament, i el marge és el 95 % central. «Per sota/sobre» només si el real cau fora del marge."""
    n = len(q)
    dist = np.array([1.0])
    for qi in q:
        dist = np.convolve(dist, [1 - qi, qi])
    cdf = np.cumsum(dist)
    lo = int(np.searchsorted(cdf, 0.025))
    hi = int(np.searchsorted(cdf, 0.975))
    p_le, p_ge = float(cdf[hits]), float(1 - (cdf[hits - 1] if hits > 0 else 0.0))
    verdict = "sota" if p_le < 0.025 else "sobre" if p_ge < 0.025 else "dins"
    exp = float(q.sum())
    return {"exp_hits": exp, "exp_rate": exp / n, "lo_rate": lo / n, "hi_rate": hi / n, "verdict": verdict}
