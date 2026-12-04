"""Sonda temporal (Understat): mira el format de la pàgina i de l'endpoint AJAX.
S'identifica honestament (User-Agent del projecte)."""
import re
import urllib.request

UA = "pronostic-laliga/0.1 (https://github.com/carlessst/pronostic-laliga; ús personal)"
TESTS = [
    ("https://understat.com/league/La_liga/2025", {}),
    ("https://understat.com/getLeagueData/La_liga/2025", {"X-Requested-With": "XMLHttpRequest",
                                                        "Referer": "https://understat.com/league/La_liga/2025"}),
    ("https://understat.com/getLeagueData/La_liga/2026", {"X-Requested-With": "XMLHttpRequest",
                                                        "Referer": "https://understat.com/league/La_liga/2026"}),
]
for url, extra in TESTS:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA, **extra})
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read().decode("utf-8", "replace")
            print(f"=== {url} {r.status} final={r.geturl()} len={len(body)} type={r.headers.get('Content-Type')}")
            m = re.search(r"<title>(.*?)</title>", body, re.S)
            print("  title:", m.group(1).strip() if m else None)
            print("  scripts:", re.findall(r'<script[^>]*src="([^"]+)"', body)[:12])
            for v in re.findall(r"var\s+(\w+)\s*=", body)[:20]:
                print("  var:", v)
            print("  head:", body[:700].replace("\n", " "))
    except Exception as exc:
        print(f"=== {url} ERROR {exc}")
