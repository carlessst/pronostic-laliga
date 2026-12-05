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
        rows.append({"fid": r.fixture_id, "kickoff": r.kickoff_utc, "home": r.home, "away": r.away,
                     "score": f"{int(r.home_goals)}-{int(r.away_goals)}", "p": p.tolist(), "fav": LABELS[fav],
                     "fav_p": float(p[fav]), "result": LABELS[y], "p_result": float(p[y]), "hit": fav == y,
                     "generated_at": off["generated_at"]})
    n = len(rows)
    out = {"n": n, "hits": sum(r["hit"] for r in rows), "rows": rows[::-1]}
    out["misses"] = n - out["hits"]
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
