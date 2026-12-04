"""Sonda temporal: fonts públiques de lesionats i sancionats de LaLiga. User-Agent honest,
una petició per pàgina i lectura del robots.txt de cada web."""
import json
import re
import urllib.request
from urllib.parse import urlparse

UA = "pronostic-laliga/0.1 (https://github.com/carlessst/pronostic-laliga; ús personal)"
PAGES = [
    "https://asesoriasfantasy.com/lesionados",
    "https://www.jornadaperfecta.com/lesionados.php",
    "https://www.futbolfantasy.com/laliga/lesionados",
    "https://www.futbolfantasy.com/laliga/sancionados",
    "https://www.comuniate.com/lesionados",
    "https://api-fantasy.llt-services.com/api/v4/players?x-lang=es",
]


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, r.read().decode("utf-8", "replace")


seen = set()
for url in PAGES:
    host = urlparse(url).scheme + "://" + urlparse(url).netloc
    if host not in seen:
        seen.add(host)
        try:
            st, rb = get(host + "/robots.txt")
            dis = [l.strip() for l in rb.splitlines() if l.lower().startswith(("disallow", "user-agent", "crawl-delay"))]
            print("ROBOTS", host, st, dis[:25])
        except Exception as exc:
            print("ROBOTS", host, "ERROR", exc)
    try:
        st, body = get(url)
        print("PAGE", url, st, "len", len(body))
        if body.lstrip().startswith(("[", "{")):
            d = json.loads(body)
            items = d if isinstance(d, list) else d.get("data", d)
            print("  JSON n", len(items) if hasattr(items, "__len__") else "?", json.dumps(items[0] if isinstance(items, list) and items else items, ensure_ascii=False)[:700])
            stat = {}
            for x in (items if isinstance(items, list) else []):
                stat[x.get("playerStatus")] = stat.get(x.get("playerStatus"), 0) + 1
            print("  playerStatus", stat)
        else:
            t = re.sub(r"<script.*?</script>|<style.*?</style>", " ", body, flags=re.S)
            t = re.sub(r"<[^>]+>", " ", t)
            t = re.sub(r"\s+", " ", t)
            for kw in ("Lesionado", "lesión", "Sancionado", "Retorno", "Vuelta"):
                i = t.find(kw)
                if i >= 0:
                    print(f"  [{kw}]", t[max(0, i - 200):i + 300])
                    break
    except Exception as exc:
        print("PAGE", url, "ERROR", exc)
