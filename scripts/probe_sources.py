"""Sonda temporal: comprova si les fonts externes responen des de GitHub Actions i com és el format.
S'identifica honestament (User-Agent del projecte) i fa una sola petició per adreça."""
import urllib.request

UA = "pronostic-laliga/0.1 (https://github.com/carlessst/pronostic-laliga; ús personal)"
URLS = [
    "https://understat.com/league/La_liga/2026",
    "https://understat.com/getLeagueData/La_liga/2026",
    "https://www.transfermarkt.com/laliga/verletztespieler/wettbewerb/ES1",
    "https://www.transfermarkt.com/laliga/sperrenundausfaelle/wettbewerb/ES1",
    "https://www.transfermarkt.com/fc-barcelona/ausfallzeiten/verein/131/saison_id/2026",
]
PATTERNS = ("JSON.parse", "datesData", "teamsData", "playersData", "verletzt", "Return expected",
            "ausfallzeiten_", "Suspended")
for url in URLS:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read().decode("utf-8", "replace")
            print(f"=== {url} {r.status} len={len(body)}")
            for pat in PATTERNS:
                i = body.find(pat)
                if i >= 0:
                    print(f"  [{pat}] ...{body[max(0, i - 80):i + 220]!r}")
            if body.lstrip().startswith("{"):
                print("  JSON head:", body[:600])
    except Exception as exc:
        print(f"=== {url} ERROR {exc}")
