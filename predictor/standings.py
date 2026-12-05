"""Classificacions segons les prediccions: punts esperats i projecció final per simulació."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .models.base import outcome

CHAMPIONS, EUROPE, RELEGATION = 4, 6, 3


def xg_outcome_probs(xg_home: float, xg_away: float, max_goals: int = 12) -> tuple[float, float, float]:
    """Probabilitats de victòria local, empat i victòria visitant si els gols de cada equip fossin Poisson
    amb mitjana l'xG que va generar en aquell partit (el càlcul habitual de l'xPts)."""
    from scipy.stats import poisson
    k = np.arange(max_goals + 1)
    g = np.outer(poisson.pmf(k, max(xg_home, 1e-9)), poisson.pmf(k, max(xg_away, 1e-9)))
    return float(np.tril(g, -1).sum()), float(np.trace(g)), float(np.triu(g, 1).sum())


def expected_points(matches: pd.DataFrame, season: str, now: pd.Timestamp,
                    probs_for: Callable[[str], tuple[float, float, float] | None]) -> list[dict]:
    """Punts reals i punts esperats (3·P(victòria) + P(empat)) dels partits jugats."""
    ko = pd.to_datetime(matches.kickoff_utc, utc=True)
    s = matches[(matches.season == season)]
    teams = sorted(set(s.home) | set(s.away))
    tab = {t: {"team": t, "pj": 0, "pts": 0, "xpts": 0.0, "n_pred": 0, "xg_for": 0.0, "xg_against": 0.0, "n_xg": 0,
               "xpts_xg": 0.0}
           for t in teams}
    played = s[(s.status == "played") & (ko[s.index] < now)]
    for r in played.itertuples():
        y = int(outcome(int(r.home_goals), int(r.away_goals)))
        for t, pts in ((r.home, (3, 1, 0)[y]), (r.away, (0, 1, 3)[y])):
            tab[t]["pj"] += 1
            tab[t]["pts"] += pts
        p = probs_for(r.fixture_id)
        if p is not None:
            ph, pd_, pa = p
            tab[r.home]["xpts"] += 3 * ph + pd_
            tab[r.away]["xpts"] += 3 * pa + pd_
            tab[r.home]["n_pred"] += 1
            tab[r.away]["n_pred"] += 1
        hx, ax = getattr(r, "home_xg", np.nan), getattr(r, "away_xg", np.nan)
        if pd.notna(hx) and pd.notna(ax):
            ph, pdr, pa = xg_outcome_probs(float(hx), float(ax))
            for t, f, c, pw, pl in ((r.home, hx, ax, ph, pa), (r.away, ax, hx, pa, ph)):
                tab[t]["xg_for"] += f
                tab[t]["xg_against"] += c
                tab[t]["n_xg"] += 1
                tab[t]["xpts_xg"] += 3 * pw + pdr
    rows = list(tab.values())
    for r in rows:
        r["diff"] = r["pts"] - r["xpts"]
        # partits jugats que encara no tenen xG (la font el publica uns dies després): s'hi compta la mitjana
        # d'xPts per partit de l'equip, i es marca com a estimat
        r["xpts_xg_est"] = r["n_xg"] < r["pj"]
        if r["n_xg"]:
            r["xpts_xg"] = r["xpts_xg"] / r["n_xg"] * r["pj"]
        r["diff_xg"] = r["pts"] - r["xpts_xg"] if r["n_xg"] else None
    # ordre: xPts segons l'xG dels partits (l'estàndard); si no n'hi ha gens, la nostra predicció
    any_xg = any(r["n_xg"] for r in rows)
    return sorted(rows, key=lambda r: (-(r["xpts_xg"] if any_xg else r["xpts"]), r["team"]))


def simulate_season(matches: pd.DataFrame, model, season: str, now: pd.Timestamp, n: int = 10000,
                    seed: int = 2026) -> list[dict]:
    """Simula `n` vegades els partits que falten amb la matriu de marcadors del model."""
    rng = np.random.default_rng(seed)
    ko = pd.to_datetime(matches.kickoff_utc, utc=True)
    s = matches[matches.season == season].assign(kickoff_utc=ko[matches.season == season])
    teams = sorted(set(s.home) | set(s.away))
    idx = {t: i for i, t in enumerate(teams)}
    k = len(teams)
    pts0, gf0, ga0 = np.zeros(k), np.zeros(k), np.zeros(k)
    done = s[(s.status == "played") & (s.kickoff_utc < now)]
    for r in done.itertuples():
        h, a, hg, ag = idx[r.home], idx[r.away], int(r.home_goals), int(r.away_goals)
        gf0[h] += hg; ga0[h] += ag; gf0[a] += ag; ga0[a] += hg
        pts0[h] += 3 if hg > ag else 1 if hg == ag else 0
        pts0[a] += 3 if ag > hg else 1 if hg == ag else 0
    pts = np.tile(pts0, (n, 1)); gf = np.tile(gf0, (n, 1)); ga = np.tile(ga0, (n, 1))
    # Partits que falten: tots els enfrontaments (local, visitant) de la doble volta que encara
    # no s'han jugat. Les fonts només publiquen el calendari amb dates unes setmanes endavant,
    # així que els que encara no tenen data també s'han de simular.
    played_pairs = set(zip(done.home, done.away))
    remaining = [(h, a) for h in teams for a in teams if h != a and (h, a) not in played_pairs]
    games = np.zeros(k)
    for h, a in played_pairs:
        games[idx[h]] += 1; games[idx[a]] += 1
    for h, a in remaining:
        games[idx[h]] += 1; games[idx[a]] += 1
    for r in (pd.Series({"home": h, "away": a}) for h, a in remaining):
        g = np.asarray(model.predict(r.home, r.away).grid, dtype=float)
        size = g.shape[0]
        cells = rng.choice(size * size, size=n, p=(g / g.sum()).ravel())
        hg, ag = np.divmod(cells, size)
        h, a = idx[r.home], idx[r.away]
        gf[:, h] += hg; ga[:, h] += ag; gf[:, a] += ag; ga[:, a] += hg
        pts[:, h] += np.where(hg > ag, 3, np.where(hg == ag, 1, 0))
        pts[:, a] += np.where(ag > hg, 3, np.where(hg == ag, 1, 0))
    # ordre: punts, diferència de gols, gols a favor, i un sorteig per als empats exactes
    key = pts * 1e6 + (gf - ga) * 1e3 + gf + rng.random((n, k)) * 0.5
    order = np.argsort(-key, axis=1)
    pos = np.empty_like(order)
    rows_ = np.arange(n)[:, None]
    pos[rows_, order] = np.arange(k)[None, :] + 1
    out = []
    for t, i in idx.items():
        p = pos[:, i]
        out.append({"team": t, "points_now": float(pts0[i]), "matches_total": int(games[i]),
                    "matches_left": int(games[i]) - int((done.home == t).sum() + (done.away == t).sum()), "mean_points": float(pts[:, i].mean()),
                    "p10": float(np.percentile(pts[:, i], 10)), "p90": float(np.percentile(pts[:, i], 90)),
                    "mean_pos": float(p.mean()), "p_first": float((p == 1).mean()),
                    "p_champions": float((p <= CHAMPIONS).mean()), "p_europe": float((p <= EUROPE).mean()),
                    "p_relegation": float((p > k - RELEGATION).mean()),
                    "pos_dist": [float((p == j).mean()) for j in range(1, k + 1)]})
    return sorted(out, key=lambda r: (r["mean_pos"], r["team"]))
