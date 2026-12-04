"""Mètriques de qualitat probabilística (y: 0 local, 1 empat, 2 visitant)."""
from __future__ import annotations

import numpy as np

LABELS = ("1", "X", "2")


def _onehot(y: np.ndarray) -> np.ndarray:
    return np.eye(3)[np.asarray(y, dtype=int)]


def log_loss(P: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(np.asarray(P)[np.arange(len(y)), np.asarray(y, dtype=int)], 1e-15, 1)
    return float(-np.log(p).mean())


def brier(P: np.ndarray, y: np.ndarray) -> float:
    return float(((np.asarray(P) - _onehot(y)) ** 2).sum(axis=1).mean())


def rps(P: np.ndarray, y: np.ndarray) -> float:
    cp, cy = np.cumsum(P, axis=1)[:, :2], np.cumsum(_onehot(y), axis=1)[:, :2]
    return float(((cp - cy) ** 2).sum(axis=1).mean() / 2)


def accuracy(P: np.ndarray, y: np.ndarray) -> float:
    return float((np.argmax(P, axis=1) == np.asarray(y)).mean())


def calibration(P: np.ndarray, y: np.ndarray, bins: int = 10) -> list[dict]:
    P, Y = np.asarray(P), _onehot(y)
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for k, label in enumerate(LABELS):
        idx = np.clip(np.digitize(P[:, k], edges) - 1, 0, bins - 1)
        for b in range(bins):
            sel = idx == b
            n = int(sel.sum())
            out.append({"outcome": label, "bin_mid": float((edges[b] + edges[b + 1]) / 2), "n": n,
                        "mean_p": float(P[sel, k].mean()) if n else None,
                        "freq": float(Y[sel, k].mean()) if n else None})
    return out


def market_probs(odds_home, odds_draw, odds_away) -> np.ndarray:
    """Probabilitats implícites normalitzades (sense marge): q_k = (1/o_k) / Σ(1/o_j)."""
    inv = 1 / np.column_stack([odds_home, odds_draw, odds_away]).astype(float)
    return inv / inv.sum(axis=1, keepdims=True)


def all_metrics(P: np.ndarray, y: np.ndarray) -> dict:
    return {"n": int(len(y)), "log_loss": log_loss(P, y), "brier": brier(P, y), "rps": rps(P, y),
            "accuracy": accuracy(P, y)}
