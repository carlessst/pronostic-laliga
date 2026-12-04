"""Sonda temporal: estructura HTML de les pàgines de lesionats i sancionats de FútbolFantasy
(robots.txt ho permet). User-Agent honest, una petició per pàgina."""
import collections
import re
import urllib.request

UA = "pronostic-laliga/0.1 (https://github.com/carlessst/pronostic-laliga; ús personal)"
for url in ("https://www.futbolfantasy.com/laliga/lesionados", "https://www.futbolfantasy.com/laliga/sancionados"):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    body = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace")
    classes = collections.Counter(c for cl in re.findall(r'class="([^"]+)"', body) for c in cl.split())
    print("CLASSES", url, [c for c, n in classes.most_common(400) if re.search(r"lesi|sanci|juga|player|equipo|team|baja|motivo|fecha|retorno|elemento|nombre", c, re.I)][:60])
    for kw in ("Lamine", "Espart", "De Jong", "Garc"):
        i = body.find(kw)
        if i > 0:
            print("SNIP", url, kw, repr(body[max(0, i - 1500):i + 1500]))
            break
