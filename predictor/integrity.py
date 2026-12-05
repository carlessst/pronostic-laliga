"""Comprovacions d'integritat de les dades, a cada actualització.

Cada comprovació torna avisos amb un nivell:
  - "error": les dades no són fiables (no s'haurien de publicar prediccions noves sense revisar-ho);
  - "avís": alguna cosa ha deixat de funcionar o va endarrerida (una font ha canviat, dades velles...).
El pipeline les desa a data/processed/integrity.json; si n'hi ha, GitHub obre un avís (issue) al repositori.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def _issue(level: str, area: str, msg: str) -> dict:
    return {"level": level, "area": area, "msg": msg}


def check_matches(m: pd.DataFrame, now: pd.Timestamp, current: str) -> list[dict]:
    out = []
    if m.fixture_id.duplicated().any():
        out.append(_issue("error", "partits", f"{int(m.fixture_id.duplicated().sum())} identificadors de partit repetits"))
    ko = pd.to_datetime(m.kickoff_utc, utc=True, format="mixed")
    played = m.status == "played"
    if (played & (m.home_goals.isna() | m.away_goals.isna())).any():
        out.append(_issue("error", "partits", "partits jugats sense resultat"))
    if (played & ((m.home_goals < 0) | (m.away_goals < 0))).any():
        out.append(_issue("error", "partits", "resultats amb gols negatius"))
    if (played & (ko > now + pd.Timedelta(hours=1))).any():
        out.append(_issue("error", "partits", "partits marcats com a jugats amb data futura"))
    stale = m[(m.status == "scheduled") & (ko < now - pd.Timedelta(hours=36))]
    if len(stale):
        out.append(_issue("avís", "resultats", f"{len(stale)} partits de fa més de 36 hores encara sense resultat "
                                              f"(p. ex. {stale.fixture_id.iloc[0]}): pot ser un ajornament o una font que falla"))
    for s, x in m.groupby("season"):
        teams = set(x.home) | set(x.away)
        if len(teams) != 20:
            out.append(_issue("error", "partits", f"temporada {s}: {len(teams)} equips en lloc de 20"))
        pairs = x.groupby(["home", "away"]).size()
        if (pairs > 1).any():
            out.append(_issue("error", "partits", f"temporada {s}: partits repetits ({int((pairs > 1).sum())})"))
        if s < current and len(x) != 380:
            out.append(_issue("error", "partits", f"temporada {s}: {len(x)} partits en lloc de 380"))
    p = m[played].dropna(subset=["home_shots", "home_sot"])
    if ((p.home_sot > p.home_shots) | (p.away_sot > p.away_shots)).any():
        out.append(_issue("avís", "estadístiques", "partits amb més xuts a porteria que xuts"))
    x = m[played].dropna(subset=["home_xg"])
    if ((x.home_xg < 0) | (x.home_xg > 8) | (x.away_xg < 0) | (x.away_xg > 8)).any():
        out.append(_issue("avís", "xG", "valors d'xG fora de rang"))
    cur = m[(m.season == current) & played]
    kc = pd.to_datetime(cur.kickoff_utc, utc=True, format="mixed")
    late = cur[(kc < now - pd.Timedelta(days=6)) & cur.home_xg.isna()]
    if len(cur) >= 20 and cur.home_xg.notna().mean() > 0.5 and len(late):
        out.append(_issue("avís", "xG", f"{len(late)} partits de fa més de 6 dies encara sense xG ni estadístiques de "
                                        f"Football-Data (p. ex. {late.fixture_id.iloc[0]}): normalment triga 2-4 dies"))
    if len(cur) >= 20:
        cov = float(cur.home_xg.notna().mean())
        if cov < 0.8:
            out.append(_issue("avís", "xG", f"només el {cov:.0%} dels partits d'aquesta temporada tenen xG: Football-Data pot "
                                            "haver deixat de publicar-lo (el model farà servir l'xG aproximat)"))
    return out


def check_files(data_dir: Path, now: pd.Timestamp, m: pd.DataFrame, current: str) -> list[dict]:
    out = []
    proc = data_dir / "processed"
    inj = proc / "injuries.json"
    if inj.exists():
        d = json.loads(inj.read_text())
        age = now - pd.Timestamp(d.get("fetched_utc"))
        if age > pd.Timedelta(hours=30):
            out.append(_issue("avís", "baixes", f"els lesionats i sancionats no s'actualitzen des de fa {age.days} dies "
                                                "(FútbolFantasy pot haver canviat la pàgina)"))
        if len(d.get("rows", [])) < 10:
            out.append(_issue("avís", "baixes", f"només {len(d.get('rows', []))} baixes a tota la lliga: pot ser que el lector "
                                                "de FútbolFantasy ja no funcioni"))
    else:
        out.append(_issue("avís", "baixes", "no hi ha fitxer de baixes"))
    ko = pd.to_datetime(m.kickoff_utc, utc=True, format="mixed")
    soon = m[(m.status == "scheduled") & (ko > now) & (ko < now + pd.Timedelta(days=3))]
    ffp = proc / "ff_lineups.json"
    ff = json.loads(ffp.read_text()) if ffp.exists() else {}
    if len(soon) >= 5 and not any(f in ff for f in soon.fixture_id):
        out.append(_issue("avís", "alineacions", f"cap alineació probable de FútbolFantasy per als {len(soon)} partits dels "
                                                 "pròxims 3 dies (es fa servir la calculada per nosaltres)"))
    lp = proc / "espn_lineups.csv"
    if lp.exists():
        lu = pd.read_csv(lp, usecols=["fixture_id"])
        recent = m[(m.season == current) & (m.status == "played") & (ko < now - pd.Timedelta(hours=12))
                   & (ko > now - pd.Timedelta(days=10))]
        missing = set(recent.fixture_id) - set(lu.fixture_id)
        if len(recent) >= 5 and len(missing) > len(recent) / 2:
            out.append(_issue("avís", "ESPN", f"{len(missing)} de {len(recent)} partits recents sense alineacions d'ESPN "
                                              "(l'API pot haver canviat)"))
    ts = proc / "espn_team_stats.csv"
    if ts.exists():
        t = pd.read_csv(ts)
        pos = t[t.stat == "possessionPct"].groupby("fixture_id").value.sum()
        if len(pos) and ((pos - 100).abs() > 2).mean() > 0.05:
            out.append(_issue("avís", "ESPN", "la possessió de molts partits no suma 100 %"))
    pred_dir = data_dir / "predictions"
    nxt = m[(m.status == "scheduled") & (ko > now + pd.Timedelta(hours=25)) & (ko < now + pd.Timedelta(days=6))]
    if len(nxt):
        have = {p.name for p in pred_dir.iterdir()} if pred_dir.exists() else set()
        lacking = [f for f in nxt.fixture_id if f not in have]
        if lacking:
            out.append(_issue("error", "prediccions", f"{len(lacking)} partits dels pròxims dies sense cap predicció "
                                                      f"(p. ex. {lacking[0]})"))
    return out


def check_predictions(pred_dir: Path) -> list[dict]:
    out = []
    bad = 0
    for f in pred_dir.glob("*/*.json"):
        try:
            d = json.loads(f.read_text())
            mk = d["markets"]
            s = mk["p_home"] + mk["p_draw"] + mk["p_away"]
            if abs(s - 1) > 1e-3 or pd.Timestamp(d["generated_at"]) >= pd.Timestamp(d["kickoff_utc"]):
                bad += 1
        except Exception:  # noqa: BLE001
            bad += 1
    if bad:
        out.append(_issue("error", "prediccions", f"{bad} fitxers de predicció il·legibles o incoherents"))
    return out


def run_checks(data_dir: Path, now: pd.Timestamp, current: str) -> dict:
    data_dir = Path(data_dir)
    m = pd.read_csv(data_dir / "processed" / "matches.csv")
    issues = check_matches(m, now, current) + check_files(data_dir, now, m, current)
    issues += check_predictions(data_dir / "predictions")
    rep = {"checked_utc": now.isoformat(), "n_errors": sum(i["level"] == "error" for i in issues),
           "n_warnings": sum(i["level"] == "avís" for i in issues), "issues": issues}
    (data_dir / "processed" / "integrity.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    return rep


def main() -> None:
    """python -m predictor.integrity: escriu un resum en Markdown per a l'avís de GitHub i torna 1 si hi ha problemes."""
    import sys
    rep = json.loads(Path("data/processed/integrity.json").read_text())
    if not rep["issues"]:
        print("Tot correcte.")
        sys.exit(0)
    lines = [f"Comprovació del {rep['checked_utc'][:16].replace('T', ' ')} UTC: {rep['n_errors']} errors i "
             f"{rep['n_warnings']} avisos.", ""]
    lines += [f"- **{i['level']}** ({i['area']}): {i['msg']}" for i in rep["issues"]]
    lines += ["", "Aquest avís l'obre automàticament el pipeline. Es tanca sol quan la comprovació torna a sortir bé."]
    Path("integrity_report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    sys.exit(1)


if __name__ == "__main__":
    main()
