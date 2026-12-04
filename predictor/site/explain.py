"""Gràfics SVG per a les pàgines explicatives (Com funciona, Rendiment, Metodologia)."""
from __future__ import annotations

import math
from html import escape

import numpy as np
from scipy.stats import poisson

from .fmt import num, pct

HOME, DRAW, AWAY, INK, SOFT, LINE = "var(--home)", "var(--draw)", "var(--away)", "var(--ink)", "var(--ink-soft)", "var(--line)"


def _svg(w: int, h: int, label: str, body: str, cls: str = "explain") -> str:
    lab = escape(label)
    return (f'<svg class="{cls}" viewBox="0 0 {w} {h}" role="img" aria-label="{lab}">'
            f"<title>{lab}</title>{body}</svg>")


def _largest_remainder(ps: list[float], total: int = 100) -> list[int]:
    raw = [p * total for p in ps]
    out = [math.floor(x) for x in raw]
    for i in sorted(range(len(ps)), key=lambda i: raw[i] - out[i], reverse=True)[: total - sum(out)]:
        out[i] += 1
    return out


def waffle(p_home: float, p_draw: float, p_away: float, home: str, away: str) -> str:
    """100 quadrats: «si el partit es jugués 100 vegades…»."""
    counts = _largest_remainder([p_home, p_draw, p_away])
    colors = [HOME] * counts[0] + [DRAW] * counts[1] + [AWAY] * counts[2]
    cell, gap = 26, 4
    body = []
    for k, c in enumerate(colors):
        r, col = divmod(k, 10)
        body.append(f'<rect x="{col * (cell + gap)}" y="{r * (cell + gap)}" width="{cell}" height="{cell}" rx="4" fill="{c}"/>')
    size = 10 * (cell + gap) - gap
    label = (f"De 100 partits iguals: {counts[0]} victòries de {home}, {counts[1]} empats i "
             f"{counts[2]} victòries de {away}")
    return _svg(size, size, label, "".join(body), "explain waffle")


def poisson_bars(lam_h: float, lam_a: float, home: str, away: str, kmax: int = 6) -> str:
    W, H, P, B = 640, 230, 40, 34
    k = np.arange(kmax + 1)
    ph, pa = poisson.pmf(k, lam_h), poisson.pmf(k, lam_a)
    top = max(ph.max(), pa.max())
    group = (W - P - 10) / (kmax + 1)
    bw = group * 0.36
    body = []
    for i in k:
        x0 = P + i * group + group * 0.12
        for j, (p, c) in enumerate(((ph[i], HOME), (pa[i], AWAY))):
            h = (H - B - 26) * p / top
            x, y = x0 + j * bw, H - B - h
            body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw - 3:.1f}" height="{h:.1f}" rx="2" fill="{c}">'
                        f'<title>{escape(home if j == 0 else away)}: {i} gols, {pct(p)}</title></rect>')
            if p >= 0.03:
                body.append(f'<text x="{x + (bw - 3) / 2:.1f}" y="{y - 5:.1f}" class="lbl" text-anchor="middle">{pct(p, 0)}</text>')
        body.append(f'<text x="{x0 + bw:.1f}" y="{H - B + 18}" class="axis" text-anchor="middle">{i}{"+" if i == kmax else ""}</text>')
    body.append(f'<line x1="{P}" x2="{W - 10}" y1="{H - B}" y2="{H - B}" stroke="{LINE}"/>')
    body.append(f'<text x="{(W + P) / 2}" y="{H - 2}" class="axis" text-anchor="middle">Gols marcats en el partit</text>')
    label = f"Probabilitat de marcar 0, 1, 2… gols: {home} (esperats {num(lam_h)}) i {away} (esperats {num(lam_a)})"
    return _svg(W, H, label, "".join(body), "explain c-poisson")


def outcome_heatmap(grid, home: str, away: str, max_goals: int = 5) -> str:
    """Taula de marcadors pintada per resultat: on guanya el local, empat i on guanya el visitant."""
    g = np.asarray(grid, dtype=float)[: max_goals + 1, : max_goals + 1]
    top = g.max() or 1
    cell, pad = 50, 56
    size = pad + cell * (max_goals + 1)
    body = [f'<text x="{pad + cell * (max_goals + 1) / 2}" y="14" class="axis" text-anchor="middle">Gols {escape(away)} →</text>',
            f'<text x="12" y="{pad + cell * (max_goals + 1) / 2}" class="axis" text-anchor="middle" '
            f'transform="rotate(-90 12 {pad + cell * (max_goals + 1) / 2})">Gols {escape(home)} →</text>']
    for k in range(max_goals + 1):
        c = pad + k * cell + cell / 2
        body.append(f'<text x="{c}" y="{pad - 10}" class="axis" text-anchor="middle">{k}</text>')
        body.append(f'<text x="{pad - 12}" y="{c + 5}" class="axis" text-anchor="middle">{k}</text>')
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            p = g[i, j]
            color = HOME if i > j else DRAW if i == j else AWAY
            a = 0.12 + 0.88 * (p / top) ** 0.7
            x, y = pad + j * cell, pad + i * cell
            body.append(f'<rect x="{x + 1}" y="{y + 1}" width="{cell - 2}" height="{cell - 2}" rx="4" fill="{color}" '
                        f'fill-opacity="{a:.3f}"><title>{i}-{j}: {pct(p)}</title></rect>')
            if p >= 0.005:
                tone = "#fff" if a > 0.5 else INK
                body.append(f'<text x="{x + cell / 2}" y="{y + cell / 2 + 5}" class="cell" style="fill:{tone}" '
                            f'text-anchor="middle">{pct(p, 0 if p >= 0.1 else 1)}</text>')
    label = f"Probabilitat de cada marcador entre {home} i {away}, pintada segons qui guanya"
    return _svg(size, size + 4, label, "".join(body), "explain heat2")


def weight_curve(half_life: float, years: int = 4) -> str:
    W, H, P = 640, 190, 44
    days = years * 365
    xs = np.linspace(0, days, 120)
    ws = np.exp(-math.log(2) * xs / half_life)

    def X(d):
        return P + d / days * (W - P - 56)

    def Y(w):
        return H - 34 - w * (H - 60)

    d = " ".join(f"{'M' if i == 0 else 'L'}{X(a):.1f},{Y(b):.1f}" for i, (a, b) in enumerate(zip(xs, ws)))
    body = [f'<line x1="{P}" x2="{X(days)}" y1="{Y(0)}" y2="{Y(0)}" stroke="{LINE}"/>',
            f'<path d="{d}" fill="none" stroke="{INK}" stroke-width="3"/>']
    for y in range(years + 1):
        body.append(f'<text x="{X(y * 365):.1f}" y="{H - 12}" class="axis" text-anchor="middle">'
                    f'{"avui" if y == 0 else f"fa {y} any" + ("s" if y > 1 else "")}</text>')
    for mult in (0, 1, 2):
        dd = mult * half_life
        if dd <= days:
            w = 0.5 ** mult
            right = X(dd) > W * 0.75
            body.append(f'<circle cx="{X(dd):.1f}" cy="{Y(w):.1f}" r="5" fill="var(--signal)" stroke="{INK}"/>'
                        f'<text x="{X(dd) + (-9 if right else 9):.1f}" y="{Y(w) - 10:.1f}" class="lbl" '
                        f'text-anchor="{"end" if right else "start"}">{"pes complet" if mult == 0 else "pesa " + pct(w, 0)}</text>')
    label = f"Pes d'un partit segons l'antiguitat: la meitat cada {int(half_life)} dies"
    return _svg(W, H, label, "".join(body), "explain c-line")


def surprise_curve() -> str:
    W, H, P = 640, 210, 48
    ps = np.linspace(0.03, 1, 150)

    def X(p):
        return P + p * (W - P - 16)

    def Y(s):
        return H - 34 - s / 3.6 * (H - 56)

    d = " ".join(f"{'M' if i == 0 else 'L'}{X(p):.1f},{Y(-math.log(p)):.1f}" for i, p in enumerate(ps))
    body = [f'<line x1="{P}" x2="{W - 16}" y1="{Y(0)}" y2="{Y(0)}" stroke="{LINE}"/>',
            f'<path d="{d}" fill="none" stroke="{INK}" stroke-width="3"/>']
    for p in (0.1, 1 / 3, 0.5, 0.9):
        s = -math.log(p)
        right = p > 0.8
        body.append(f'<circle cx="{X(p):.1f}" cy="{Y(s):.1f}" r="5" fill="var(--signal)" stroke="{INK}"/>'
                    f'<text x="{X(p) + (-4 if right else 9):.1f}" y="{Y(s) - 12:.1f}" class="lbl" '
                    f'text-anchor="{"end" if right else "start"}">{pct(p, 0)} → {num(s)}</text>')
    for t in (0, 0.25, 0.5, 0.75, 1):
        body.append(f'<text x="{X(t):.1f}" y="{H - 12}" class="axis" text-anchor="middle">{int(t * 100)}</text>')
    body.append(f'<text x="{W - 16}" y="18" class="axis" text-anchor="end">Eix horitzontal: probabilitat donada al resultat (%)</text>')
    body.append(f'<text x="{P - 8}" y="{Y(3) + 4:.1f}" class="axis" text-anchor="end">3</text>'
                f'<text x="{P - 8}" y="{Y(0) + 4:.1f}" class="axis" text-anchor="end">0</text>')
    label = "Sorpresa (log loss) segons la probabilitat que s'havia donat al resultat que va passar"
    return _svg(W, H, label, "".join(body), "explain c-line")


def backtest_timeline() -> str:
    W, H = 640, 112
    first, last = 2005, 2027
    P = 22

    def X(y):
        return P + (y - first) / (last - first) * (W - 2 * P)

    spans = [(2005, 2022, "Només per aprendre", SOFT, "#fff"), (2022, 2024, "Validació", "var(--signal)", INK),
             (2024, 2026, "Test", INK, "#fff"), (2026, 2027, "Ara", HOME, "#fff")]
    body = []
    for a, b, lab, fill, tone in spans:
        body.append(f'<rect x="{X(a):.1f}" y="18" width="{X(b) - X(a) - 2:.1f}" height="44" rx="5" fill="{fill}"/>'
                    f'<text x="{(X(a) + X(b)) / 2:.1f}" y="45" class="lbl" style="fill:{tone}" text-anchor="middle">{lab}</text>')
    for y in (2005, 2010, 2015, 2020, 2022, 2024, 2026):
        body.append(f'<text x="{X(y):.1f}" y="82" class="axis" text-anchor="middle">{y}</text>')
    body.append(f'<text x="{W / 2}" y="104" class="axis" text-anchor="middle">Cada setmana, el model només coneix els partits anteriors</text>')
    return _svg(W, H, "Línia del temps del backtest: aprenentatge, validació, test i temporada actual", "".join(body), "explain c-wide")


def model_bars(summary: dict, names: dict, part: str = "test") -> str:
    rows = [(names.get(k, k), v[part]["log_loss"], k) for k, v in summary.items() if part in v]
    rows.append(("A l'atzar (⅓ cadascun)", math.log(3), "random"))
    rows.sort(key=lambda r: r[1])
    W, bh, gap, L = 640, 30, 10, 250
    H = len(rows) * (bh + gap) + 30
    lo, hi = 0.90, 1.12

    def X(v):
        return L + (v - lo) / (hi - lo) * (W - L - 70)

    body = []
    for i, (lab, v, key) in enumerate(rows):
        y = i * (bh + gap) + 4
        fill = {"dixon-coles": HOME, "mercat": AWAY, "random": LINE}.get(key, DRAW)
        body.append(f'<text x="{L - 10}" y="{y + bh / 2 + 5}" class="lbl" text-anchor="end">{escape(lab)}</text>'
                    f'<rect x="{L}" y="{y}" width="{X(v) - L:.1f}" height="{bh}" rx="4" fill="{fill}"/>'
                    f'<text x="{X(v) + 6:.1f}" y="{y + bh / 2 + 5}" class="lbl">{num(v, 3)}</text>')
    body.append(f'<text x="{L}" y="{H - 6}" class="axis">Més curt és millor (menys sorpresa)</text>')
    return _svg(W, H, "Log loss de cada model a les temporades de test", "".join(body), "explain c-wide")


def strengths_scatter(strengths: list[dict]) -> str:
    W, H, P = 680, 440, 56
    xs = [s["attack"] for s in strengths]
    ys = [1 / s["defense"] for s in strengths]
    x0, x1 = min(xs + [1]) - 0.08, max(xs + [1]) + 0.08
    y0, y1 = min(ys + [1]) - 0.08, max(ys + [1]) + 0.08

    def X(v):
        return P + (v - x0) / (x1 - x0) * (W - P - 20)

    def Y(v):
        return H - P - (v - y0) / (y1 - y0) * (H - P - 20)

    body = [f'<line x1="{X(1):.1f}" x2="{X(1):.1f}" y1="10" y2="{H - P}" stroke="{LINE}" stroke-dasharray="5 4"/>',
            f'<line x1="{P}" x2="{W - 20}" y1="{Y(1):.1f}" y2="{Y(1):.1f}" stroke="{LINE}" stroke-dasharray="5 4"/>',
            f'<text x="{W - 24}" y="26" class="axis" text-anchor="end">Marquen molt i encaixen poc</text>',
            f'<text x="{P + 6}" y="{H - P - 10}" class="axis">Marquen poc i encaixen molt</text>',
            f'<text x="{(W + P) / 2}" y="{H - 14}" class="axis" text-anchor="middle">Atac (1 = equip mitjà) →</text>',
            f'<text x="16" y="{(H - P) / 2}" class="axis" text-anchor="middle" transform="rotate(-90 16 {(H - P) / 2})">Solidesa defensiva →</text>']
    placed: list[tuple[float, float, float, float]] = []

    def free(x0_, y0_, w_, h_):
        return all(x0_ + w_ < a or a + c < x0_ or y0_ + h_ < b or b + d < y0_ for a, b, c, d in placed)

    pts = sorted(zip(strengths, xs, ys), key=lambda t: -t[2])
    for s, x, y in pts:
        body.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="6" fill="{HOME}" fill-opacity=".85">'
                    f'<title>{escape(s["team"])}: atac {num(x)}, defensa {num(s["defense"])}</title></circle>')
        placed.append((X(x) - 6, Y(y) - 6, 12, 12))
    for s, x, y in pts:
        w_, h_ = 6.6 * len(s["team"]), 13
        cx, cy = X(x), Y(y)
        options = [(cx + 9, cy - 6), (cx - 9 - w_, cy - 6), (cx + 9, cy - 18), (cx + 9, cy + 6),
                   (cx - 9 - w_, cy - 18), (cx - 9 - w_, cy + 6), (cx - w_ / 2, cy - 22), (cx - w_ / 2, cy + 10)]
        options = [(a, b) for a, b in options if a >= P and a + w_ <= W - 4]
        bx, by = next(((a, b) for a, b in options if free(a, b, w_, h_)), options[0] if options else (cx + 9, cy - 6))
        placed.append((bx, by, w_, h_))
        body.append(f'<text x="{bx:.1f}" y="{by + 10:.1f}" class="tiny">{escape(s["team"])}</text>')
    return _svg(W, H, "Mapa d'equips segons atac i defensa", "".join(body), "explain c-scatter")
