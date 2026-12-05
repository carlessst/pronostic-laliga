"""Gràfics SVG generats al servidor (sense JavaScript)."""
from __future__ import annotations

from html import escape

import numpy as np

from .fmt import pct

HOME, DRAW, AWAY = "var(--home)", "var(--draw)", "var(--away)"


def bar_1x2(p_home: float, p_draw: float, p_away: float, home: str = "Local", away: str = "Visitant") -> str:
    """Barra apilada; cada segment porta el seu text (no només color)."""
    parts, x = [], 0.0
    for p, color, label in ((p_home, HOME, "1"), (p_draw, DRAW, "X"), (p_away, AWAY, "2")):
        w = p * 100
        parts.append(f'<rect x="{x:.3f}" y="0" width="{w:.3f}" height="10" fill="{color}"/>')
        x += w
    title = f"Victòria {escape(home)} {pct(p_home)}, empat {pct(p_draw)}, victòria {escape(away)} {pct(p_away)}"
    return (f'<svg class="bar1x2" viewBox="0 0 100 10" preserveAspectRatio="none" role="img" '
            f'aria-label="{title}"><title>{title}</title>{"".join(parts)}</svg>')


def score_heatmap(grid, home: str, away: str, max_goals: int = 5) -> str:
    g = np.asarray(grid, dtype=float)[: max_goals + 1, : max_goals + 1]
    top = g.max() or 1
    cell, pad = 44, 34
    size = pad + cell * (max_goals + 1)
    out = [f'<svg class="heatmap" viewBox="0 0 {size} {size + 4}" role="img" '
           f'aria-label="Probabilitat de cada marcador entre {escape(home)} i {escape(away)}">'
           f'<title>Probabilitat de cada marcador ({escape(home)} en files, {escape(away)} en columnes)</title>']
    for k in range(max_goals + 1):
        c = pad + k * cell + cell / 2
        out.append(f'<text x="{c}" y="{pad - 12}" class="axis" text-anchor="middle">{k}</text>')
        out.append(f'<text x="{pad - 12}" y="{c + 5}" class="axis" text-anchor="middle">{k}</text>')
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            p = g[i, j]
            a = 0.06 + 0.94 * (p / top) ** 0.8
            x, y = pad + j * cell, pad + i * cell
            tone = "#fff" if a > 0.55 else "var(--ink)"
            out.append(f'<rect x="{x + 1}" y="{y + 1}" width="{cell - 2}" height="{cell - 2}" rx="3" '
                       f'fill="var(--ink-blue)" fill-opacity="{a:.3f}"><title>{i}-{j}: {pct(p)}</title></rect>')
            if p >= 0.01:
                out.append(f'<text x="{x + cell / 2}" y="{y + cell / 2 + 5}" class="cell" fill="{tone}" '
                           f'text-anchor="middle">{pct(p, 0)}</text>')
    out.append("</svg>")
    return "".join(out)


def calibration_plot(bins: list[dict]) -> str:
    W, H, P = 320, 320, 40
    inner = W - 2 * P

    def xy(px, py):
        return P + px * inner, H - P - py * inner

    out = [f'<svg class="calib" viewBox="0 0 {W} {H}" role="img" aria-label="Corba de calibratge: probabilitat '
           f'prevista contra freqüència observada"><title>Calibratge: prevista (horitzontal) vs observada (vertical)</title>']
    x0, y0 = xy(0, 0); x1, y1 = xy(1, 1)
    out.append(f'<rect x="{x0}" y="{y1}" width="{inner}" height="{inner}" class="frame"/>')
    out.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" class="diag"/>')
    for t in (0, 0.25, 0.5, 0.75, 1):
        tx, ty = xy(t, 0)
        lab = f"{t:.2f}".replace(".", ",")
        out.append(f'<text x="{tx}" y="{ty + 16}" class="axis" text-anchor="middle">{lab}</text>')
        sx, sy = xy(0, t)
        out.append(f'<text x="{sx - 6}" y="{sy + 4}" class="axis" text-anchor="end">{lab}</text>')
    colors = {"1": HOME, "X": DRAW, "2": AWAY}
    for label, color in colors.items():
        pts = [b for b in bins if b["outcome"] == label and b["n"] >= 10]
        if len(pts) >= 2:
            path = " ".join(f"{'M' if k == 0 else 'L'}{xy(b['mean_p'], b['freq'])[0]:.1f},{xy(b['mean_p'], b['freq'])[1]:.1f}"
                            for k, b in enumerate(pts))
            out.append(f'<path d="{path}" class="line" stroke="{color}"/>')
        for b in pts:
            cx, cy = xy(b["mean_p"], b["freq"])
            r = 2.5 + min(b["n"], 300) ** 0.5 / 3
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{color}"><title>{label}: prevista '
                       f'{pct(b["mean_p"])}, observada {pct(b["freq"])} ({b["n"]} partits)</title></circle>')
    out.append("</svg>")
    return "".join(out)


def line_chart(series: dict[str, list[tuple[str, float]]], height: int = 160) -> str:
    """Una o més sèries (etiqueta -> [(data, valor)]). La primera en color local, la segona visitant."""
    W, H, P = 640, height, 36
    allv = [v for s in series.values() for _, v in s]
    if not allv:
        return ""
    lo, hi = min(allv), max(allv)
    if hi - lo < 1e-9:
        hi, lo = hi + 1, lo - 1
    n = max(len(s) for s in series.values())
    colors = [HOME, AWAY, DRAW]
    names = ", ".join(escape(k) for k in series)
    out = [f'<svg class="linechart" viewBox="0 0 {W} {H}" role="img" aria-label="Evolució del rating Elo: {names}">'
           f'<title>Evolució del rating Elo: {names}</title>']
    for v in (lo, (lo + hi) / 2, hi):
        y = H - P / 2 - (v - lo) / (hi - lo) * (H - P)
        out.append(f'<line x1="{P}" x2="{W - 8}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>'
                   f'<text x="{P - 6}" y="{y + 4:.1f}" class="axis" text-anchor="end">{v:.0f}</text>')
    for (name, s), color in zip(series.items(), colors):
        if not s:
            continue
        off = n - len(s)
        pts = [(P + (off + k) / max(n - 1, 1) * (W - P - 8), H - P / 2 - (v - lo) / (hi - lo) * (H - P))
               for k, (_, v) in enumerate(s)]
        d = " ".join(f"{'M' if k == 0 else 'L'}{x:.1f},{y:.1f}" for k, (x, y) in enumerate(pts))
        out.append(f'<path d="{d}" class="line" stroke="{color}"><title>{escape(name)}</title></path>')
        x, y = pts[-1]
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{color}"/>')
    out.append("</svg>")
    return "".join(out)


def position_strip(dist: list[float]) -> str:
    """Franja horitzontal amb la probabilitat de cada posició final."""
    n = len(dist)
    top = max(dist) or 1
    cells = []
    for i, p in enumerate(dist):
        a = 0.06 + 0.94 * (p / top)
        cells.append(f'<rect x="{i * 6}" y="0" width="5" height="14" fill="var(--ink-blue)" fill-opacity="{a:.2f}">'
                     f'<title>{i + 1}a posició: {pct(p)}</title></rect>')
    best = max(range(n), key=lambda i: dist[i]) + 1
    return (f'<svg class="posstrip" viewBox="0 0 {n * 6} 14" role="img" aria-label="Posició més probable: {best}a">'
            f'{"".join(cells)}</svg>')


_LINE = [({"G", "GK"}, 0), ({"CD", "CD-L", "CD-R", "CB", "LB", "RB", "LWB", "RWB", "D", "SW"}, 1), ({"DM", "DM-L", "DM-R", "CDM"}, 2),
         ({"CM", "CM-L", "CM-R", "LM", "RM", "M"}, 3), ({"AM", "AM-L", "AM-R", "LW", "RW", "CAM"}, 4),
         ({"F", "CF", "CF-L", "CF-R", "ST", "SS", "FW"}, 5)]


def _line(pos: str) -> int:
    for s, n in _LINE:
        if pos in s:
            return n
    return 3


def _side(pos: str) -> int:
    if pos.endswith("-L") or pos in ("LB", "LM", "LW", "LWB"):
        return 0
    if pos.endswith("-R") or pos in ("RB", "RM", "RW", "RWB"):
        return 2
    return 1


def pitch(home: str, home_lu: dict, away: str, away_lu: dict) -> str:
    """Camp amb els dos onzes: el local a baix, el visitant a dalt. Dorsal dins el cercle i nom a sota."""
    W, H = 360, 560

    def place(lu, bottom: bool, color: str):
        starters = [p for p in lu.get("players", []) if p.get("starter")]
        lines: dict[int, list] = {}
        for p in starters:
            lines.setdefault(_line(p.get("pos", "")), []).append(p)
        used = sorted(lines)
        out = []
        for rank, ln in enumerate(used):
            ps = sorted(lines[ln], key=lambda p: _side(p.get("pos", "")))
            frac = rank / max(len(used) - 1, 1)
            y = (H - 34 - frac * (H / 2 - 70)) if bottom else (34 + frac * (H / 2 - 70))
            for i, p in enumerate(ps):
                x = W * (i + 1) / (len(ps) + 1)
                if not bottom:
                    x = W - x  # el visitant ataca cap avall: la seva esquerra és a la dreta
                name = escape(str(p.get("short") or p.get("name") or ""))
                out.append(f'<g><title>{escape(str(p.get("name")))}</title>'
                           f'<circle cx="{x:.0f}" cy="{y:.0f}" r="14" fill="{color}" stroke="#fff" stroke-width="2"/>'
                           f'<text x="{x:.0f}" y="{y + 5:.0f}" class="num" text-anchor="middle">{escape(str(p.get("number") or ""))}</text>'
                           f'<text x="{x:.0f}" y="{y + 29:.0f}" class="pname" text-anchor="middle">{name}</text></g>')
        return out

    body = [f'<rect x="0" y="0" width="{W}" height="{H}" rx="8" fill="#2f7d4f"/>',
            f'<g fill="none" stroke="rgba(255,255,255,.7)" stroke-width="2">'
            f'<rect x="10" y="10" width="{W - 20}" height="{H - 20}"/>'
            f'<line x1="10" y1="{H / 2}" x2="{W - 10}" y2="{H / 2}"/><circle cx="{W / 2}" cy="{H / 2}" r="46"/>'
            f'<rect x="{W / 2 - 80}" y="10" width="160" height="70"/><rect x="{W / 2 - 80}" y="{H - 80}" width="160" height="70"/>'
            f'<rect x="{W / 2 - 36}" y="10" width="72" height="26"/><rect x="{W / 2 - 36}" y="{H - 36}" width="72" height="26"/></g>']
    body += place(away_lu, False, AWAY) + place(home_lu, True, HOME)
    fh, fa = home_lu.get("formation") or "", away_lu.get("formation") or ""
    label = f"Onzes inicials: {home} ({fh}) a baix i {away} ({fa}) a dalt"
    return (f'<svg class="pitch" viewBox="0 0 {W} {H}" role="img" aria-label="{escape(label)}"><title>{escape(label)}</title>'
            f'{"".join(body)}</svg>')
