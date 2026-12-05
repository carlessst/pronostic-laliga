"""Gràfics SVG generats al servidor (sense JavaScript)."""
from __future__ import annotations

import pandas as pd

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


_MES_CURT = ["gen", "feb", "març", "abr", "maig", "juny", "jul", "ag", "set", "oct", "nov", "des"]


def _nice_step(span: float) -> float:
    raw = span / 5
    mag = 10 ** np.floor(np.log10(raw)) if raw > 0 else 1
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def line_chart(series: dict[str, list[tuple[str, float]]], height: int = 260, label: str = "rating Elo",
               decimals: int = 0) -> str:
    """Una o més sèries (etiqueta -> [(data ISO, valor)]) sobre un eix de temps real.

    La primera sèrie va en color local i la segona en visitant. L'eix X mostra els mesos
    (i l'any quan canvia), i cada partit és un punt amb la data i el rating al passar-hi.
    """
    W, H = 470, height
    L, R, T, B = 40, 8, 10, 28  # marges: esquerra (valors), dreta, dalt, baix (dates)
    pts_all = [(pd.Timestamp(d), v) for s in series.values() for d, v in s]
    if not pts_all:
        return ""
    vals = [v for _, v in pts_all]
    lo, hi = min(vals), max(vals)
    pad = max((hi - lo) * 0.08, 0.5 if decimals else 5)
    lo, hi = lo - pad, hi + pad
    t0, t1 = min(t for t, _ in pts_all), max(t for t, _ in pts_all)
    span = max((t1 - t0).total_seconds(), 86400.0)

    def X(t):
        return L + (pd.Timestamp(t) - t0).total_seconds() / span * (W - L - R)

    def Y(v):
        return T + (hi - v) / (hi - lo) * (H - T - B)

    colors = [HOME, AWAY, DRAW]
    names = ", ".join(escape(k) for k in series)
    first = min(pts_all)[0]
    title = f"Evolució: {label} de {names}, del {first.day}/{first.month}/{first.year} al {t1.day}/{t1.month}/{t1.year}"
    out = [f'<svg class="linechart" viewBox="0 0 {W} {H}" role="img" aria-label="{title}"><title>{title}</title>']
    # eix Y: tres valors arrodonits
    step = _nice_step(hi - lo)
    v = np.ceil(lo / step) * step
    while v <= hi:
        y = Y(v)
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>'
                   f'<text x="{L - 6}" y="{y + 4:.1f}" class="axis" text-anchor="end">{f"{v:.{0 if step >= 1 else 1}f}".replace(".", ",")}</text>')
        v += step
    # eix X: inici de cada mes, espaiat perquè no s'encavalquin les etiquetes
    months = pd.date_range(t0.normalize().replace(day=1), t1, freq="MS")
    months = [mo for mo in months if mo >= t0.normalize() - pd.Timedelta(days=1)] or [t0]
    every = max(1, int(np.ceil(len(months) / 6)))
    prev_year = None
    for k, mo in enumerate(months):
        x = X(mo)
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{T}" y2="{H - B}" class="vgrid"/>')
        if k % every:
            continue
        lab = _MES_CURT[mo.month - 1]
        if mo.year != prev_year:
            lab += f" {str(mo.year)[2:]}"
            prev_year = mo.year
        out.append(f'<text x="{x:.1f}" y="{H - B + 16}" class="axis" text-anchor="middle">{lab}</text>')
    out.append(f'<line x1="{L}" x2="{W - R}" y1="{H - B}" y2="{H - B}" class="baseline"/>')
    for (name, s), color in zip(series.items(), colors):
        if not s:
            continue
        pts = [(X(d), Y(v), d, v) for d, v in s]
        d = " ".join(f"{'M' if k == 0 else 'L'}{x:.1f},{y:.1f}" for k, (x, y, _, _) in enumerate(pts))
        out.append(f'<path d="{d}" class="line" stroke="{color}"><title>{escape(name)}</title></path>')
        for x, y, dt, v in pts:
            t = pd.Timestamp(dt)
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{color}" class="dot">'
                       f'<title>{escape(name)} · {t.day}/{t.month}/{t.year}: {f"{v:.{decimals}f}".replace(".", ",")}</title></circle>')
        x, y = pts[-1][:2]
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}"/>')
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
         ({"F", "CF", "CF-L", "CF-R", "ST", "SS", "FW", "LF", "RF"}, 5)]


def _line(pos: str) -> int:
    for s, n in _LINE:
        if pos in s:
            return n
    return 3


def _xorder(pos: str) -> int:
    """Ordre d'esquerra a dreta dins d'una línia: lateral/extrem esquerre, interior esquerre, centre..."""
    if pos in ("LB", "LWB", "LM", "LW", "LF"):
        return 0
    if pos in ("RB", "RWB", "RM", "RW", "RF"):
        return 4
    if pos.endswith("-L"):
        return 1
    if pos.endswith("-R"):
        return 3
    return 2


def _short(name: str, crowded: bool) -> str:
    """Nom per al camp: si la línia va plena, inicial + cognom («L. Yamal»)."""
    if not crowded or len(name) <= 10:
        return name
    parts = name.split()
    if len(parts) >= 2 and "." not in parts[0]:
        name = f"{parts[0][0]}. {' '.join(parts[1:])}"
    return name if len(name) <= 13 else name[:12] + "…"


def _side(pos: str) -> int:
    if pos.endswith("-L") or pos in ("LB", "LM", "LW", "LWB"):
        return 0
    if pos.endswith("-R") or pos in ("RB", "RM", "RW", "RWB"):
        return 2
    return 1


def prob_color(p: float, light: bool = False) -> str:
    """Escala de color per a una probabilitat: vermell (0 %) → taronja → groc → verd (100 %)."""
    h = max(0.0, min(1.0, p)) * 125
    return f"hsl({h:.0f}, 70%, {88 if light else 42}%)"


def _player_svg(p: dict, x: float, y: float, color: str, crowded: bool, tight: bool) -> str:
    """Un jugador al camp: cercle amb el dorsal, nom, ⚽ gols i 👟 assistències, % de titular i dubte."""
    name = escape(_short(str(p.get("short") or p.get("name") or ""), crowded))
    st = p.get("st") or {}
    ga = []
    if st.get("goals"):
        ga.append(f'⚽{st["goals"]}')
    if st.get("assists"):
        ga.append(f'👟{st["assists"]}')
    tip = escape(str(p.get("name")))
    if st:
        tip += escape(f" · {st.get('apps', 0)} partits, {st.get('goals', 0)} gols, {st.get('assists', 0)} assistències")
    if p.get("doubt"):
        tip += escape(f" · dubte: {p['doubt']}")
    if p.get("card_risk"):
        tip += escape(f" · {st.get('yellow')} grogues: a una de la sanció")
    if p.get("p_start") is not None:
        tip += escape(f" · {round(p['p_start'] * 100)} % de ser titular")
    return (f'<g><title>{tip}</title>'
               f'<circle cx="{x:.0f}" cy="{y:.0f}" r="14" fill="{color}" stroke="#fff" stroke-width="2"/>'
               f'<text x="{x:.0f}" y="{y + 5:.0f}" class="num" text-anchor="middle">{escape(str(p.get("number") or ""))}</text>'
               + (f'<circle cx="{x + 12:.0f}" cy="{y - 11:.0f}" r="5" fill="#e0a800" stroke="#fff" stroke-width="1.5"/>'
                  if p.get("doubt") else "")
               + (f'<g class="cardrisk"><rect x="{x + 9:.0f}" y="{y - 19:.0f}" width="8" height="11" rx="1.5" fill="#ffd400" stroke="#1d1d1d" stroke-width="1"/>'
                  f'<text x="{x + 13:.0f}" y="{y - 10.5:.0f}" text-anchor="middle" class="cardnum">!</text></g>'
                  if p.get("card_risk") else "")
               + (f'<rect x="{x - 37:.0f}" y="{y - 20:.0f}" width="24" height="12" rx="6" fill="{prob_color(p["p_start"])}"/>'
                  f'<text x="{x - 25:.0f}" y="{y - 11:.0f}" class="pprob" text-anchor="middle">{round(p["p_start"] * 100)}%</text>'
                  if p.get("p_start") is not None else "")
               + f'<text x="{x:.0f}" y="{y + 29:.0f}" class="pname{' tight' if tight else ''}" text-anchor="middle">{name}</text>'
               + (f'<text x="{x:.0f}" y="{y + 41:.0f}" class="pstat" text-anchor="middle">{" ".join(ga)}</text>'
                  if ga else "")
               + '</g>')


def pitch(home: str, home_lu: dict, away: str, away_lu: dict, title: str = "Onzes inicials") -> str:
    """Camp amb els dos onzes: el local a baix, el visitant a dalt. Dorsal dins el cercle i nom a sota."""
    W, H = 360, 700

    def place(lu, bottom: bool, color: str):
        starters = [p for p in lu.get("players", []) if p.get("starter")]
        out = []
        if starters and all(p.get("xy") for p in starters):
            # posicions de FútbolFantasy: x d'esquerra a dreta i y de l'atac (0) a la porteria (100)
            for p in starters:
                fx, fy = p["xy"]
                x = 22 + fx / 100 * (W - 44)
                y = H / 2 + 30 + (max(fy, 12) - 12) / 78 * (H / 2 - 66)
                if not bottom:
                    x, y = W - x, H - y
                out.append(_player_svg(p, x, y, color, crowded=True, tight=False))
            return out
        lines: dict[int, list] = {}
        for p in starters:
            lines.setdefault(_line(p.get("pos", "")), []).append(p)
        used = sorted(lines)
        out = []
        for rank, ln in enumerate(used):
            ps = sorted(lines[ln], key=lambda p: _xorder(p.get("pos", "")))
            crowded = len(ps) >= 4
            frac = rank / max(len(used) - 1, 1)
            y = (H - 34 - frac * (H / 2 - 70)) if bottom else (34 + frac * (H / 2 - 70))
            for i, p in enumerate(ps):
                x = W * (i + 1) / (len(ps) + 1)
                if not bottom:
                    x = W - x  # el visitant ataca cap avall: la seva esquerra és a la dreta
                out.append(_player_svg(p, x, y, color, crowded, len(ps) >= 5))
        return out

    body = [f'<rect x="0" y="0" width="{W}" height="{H}" rx="8" fill="#2f7d4f"/>',
            f'<g fill="none" stroke="rgba(255,255,255,.7)" stroke-width="2">'
            f'<rect x="10" y="10" width="{W - 20}" height="{H - 20}"/>'
            f'<line x1="10" y1="{H / 2}" x2="{W - 10}" y2="{H / 2}"/><circle cx="{W / 2}" cy="{H / 2}" r="46"/>'
            f'<rect x="{W / 2 - 80}" y="10" width="160" height="70"/><rect x="{W / 2 - 80}" y="{H - 80}" width="160" height="70"/>'
            f'<rect x="{W / 2 - 36}" y="10" width="72" height="26"/><rect x="{W / 2 - 36}" y="{H - 36}" width="72" height="26"/></g>']
    body += place(away_lu, False, AWAY) + place(home_lu, True, HOME)
    fh, fa = home_lu.get("formation") or "", away_lu.get("formation") or ""
    fh, fa = (f" ({fh})" if fh else ""), (f" ({fa})" if fa else "")
    label = f"{title}: {home}{fh} a baix i {away}{fa} a dalt"
    return (f'<svg class="pitch" style="width:100%;max-width:340px;height:auto" viewBox="0 0 {W} {H}" role="img" aria-label="{escape(label)}"><title>{escape(label)}</title>'
            f'{"".join(body)}</svg>')


def position_chart(series: dict[str, list[tuple[int, int, str]]], n_teams: int = 20, n_rounds: int = 38) -> str:
    """Posició a la classificació després de cada partit: X = jornada (partits jugats), Y = posició (1a a dalt).
    Franges de color: Champions (1-4), Europa League (5), Conference (6) i descens (últims 3)."""
    W, H = 520, 300
    L, R, T, B = 30, 26, 10, 40
    kmax = max([k for s in series.values() for k, *_ in s] + [1])
    xmax = max(kmax + 1, min(n_rounds, kmax + 3))

    def X(k):
        return L + (k - 1) / max(xmax - 1, 1) * (W - L - R)

    def Y(p):
        return T + (p - 1) / max(n_teams - 1, 1) * (H - T - B)

    out = [f'<svg class="poschart" viewBox="0 0 {W} {H}" role="img" aria-label="Posició a la classificació després de cada jornada">'
           f'<title>Posició a la classificació després de cada jornada: {escape(", ".join(series))}</title>']
    half = (H - T - B) / max(n_teams - 1, 1) / 2
    for lo, hi, col in ((1, 4, "#1b3a8a"), (5, 5, "#e07b17"), (6, 6, "#2e9e4f"), (n_teams - 2, n_teams, "#c2453a")):
        out.append(f'<rect x="{L}" y="{Y(lo) - half:.1f}" width="{W - L - R}" height="{Y(hi) - Y(lo) + 2 * half:.1f}" fill="{col}" opacity=".09"/>')
    for p in (1, 5, 10, 15, n_teams):
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(p):.1f}" y2="{Y(p):.1f}" class="grid"/>'
                   f'<text x="{L - 6}" y="{Y(p) + 4:.1f}" class="axis" text-anchor="end">{p}</text>')
    step = 1 if xmax <= 12 else 2 if xmax <= 24 else 5
    for k in range(1, xmax + 1):
        if k == 1 or k % step == 0:
            out.append(f'<text x="{X(k):.1f}" y="{H - B + 17}" class="axis" text-anchor="middle">{k}</text>')
    out.append(f'<text x="{(L + W - R) / 2:.0f}" y="{H - 2}" class="axis" text-anchor="middle">Jornada (partits jugats)</text>')
    for (name, s), color in zip(series.items(), (HOME, AWAY)):
        if not s:
            continue
        d = " ".join(f"{'M' if i == 0 else 'L'}{X(k):.1f},{Y(p):.1f}" for i, (k, p, _) in enumerate(s))
        out.append(f'<path d="{d}" class="line" stroke="{color}" fill="none" stroke-width="2.5" stroke-linejoin="round"/>')
        for k, p, day in s:
            y, mo, dd = day.split("-")
            out.append(f'<circle cx="{X(k):.1f}" cy="{Y(p):.1f}" r="3" fill="{color}"><title>{escape(name)} · jornada {k} '
                       f'({int(dd)}/{int(mo)}): {p}a</title></circle>')
        k, p, _ = s[-1]
        out.append(f'<text x="{X(k) + 7:.1f}" y="{Y(p) + 4:.1f}" class="poslbl" fill="{color}">{p}a</text>')
    out.append("</svg>")
    return "".join(out)


def goal_minutes_chart(gm: dict, color: str = HOME, title: str = "") -> str:
    """Columnes per franges de 15 minuts: gols marcats cap amunt i encaixats cap avall."""
    W, H = 420, 210
    L, R, T, B = 26, 8, 18, 18
    mid = T + (H - T - B) / 2
    top = max(max(gm["scored"]), max(gm["conceded"]), 1)
    half = (H - T - B) / 2 - 12
    bw = (W - L - R) / 6
    lab = escape(title or "Gols per franges de 15 minuts")
    out = [f'<svg class="gmchart" viewBox="0 0 {W} {H}" role="img" aria-label="{lab}: '
           + escape(", ".join(f"{b}: {s} marcats i {c} encaixats" for b, s, c in zip(gm["labels"], gm["scored"], gm["conceded"])))
           + f'"><title>{lab}</title>']
    out.append(f'<line x1="{L}" x2="{W - R}" y1="{mid:.1f}" y2="{mid:.1f}" class="baseline"/>')
    out.append(f'<line x1="{L + 3 * bw:.1f}" x2="{L + 3 * bw:.1f}" y1="{T - 4}" y2="{H - B + 2}" class="half"/>')
    out.append(f'<text x="{L + 1.5 * bw:.1f}" y="{T - 6}" class="axis" text-anchor="middle">1a part</text>'
               f'<text x="{L + 4.5 * bw:.1f}" y="{T - 6}" class="axis" text-anchor="middle">2a part</text>')
    for k, (s, c, b) in enumerate(zip(gm["scored"], gm["conceded"], gm["labels"])):
        x = L + k * bw + bw * 0.18
        w = bw * 0.64
        hs, hc = s / top * half, c / top * half
        out.append(f'<rect x="{x:.1f}" y="{mid - hs:.1f}" width="{w:.1f}" height="{hs:.1f}" fill="{color}" rx="2"><title>{b}: {s} gols marcats</title></rect>')
        out.append(f'<rect x="{x:.1f}" y="{mid:.1f}" width="{w:.1f}" height="{hc:.1f}" fill="#9aa3ad" rx="2"><title>{b}: {c} gols encaixats</title></rect>')
        if s:
            out.append(f'<text x="{x + w / 2:.1f}" y="{mid - hs - 3:.1f}" class="gmn" text-anchor="middle">{s}</text>')
        if c:
            out.append(f'<text x="{x + w / 2:.1f}" y="{mid + hc + 10:.1f}" class="gmn" text-anchor="middle">{c}</text>')
        out.append(f'<text x="{x + w / 2:.1f}" y="{H - 3}" class="axis" text-anchor="middle">{b}</text>')
    out.append(f'<text x="2" y="{mid - 4:.1f}" class="axis">↑</text><text x="2" y="{mid + 12:.1f}" class="axis">↓</text>')
    out.append("</svg>")
    return "".join(out)
