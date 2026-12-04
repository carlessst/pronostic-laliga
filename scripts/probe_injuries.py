"""Sonda temporal: capçaleres d'equip i elements a FútbolFantasy. User-Agent honest."""
import re
import urllib.request

UA = "pronostic-laliga/0.1 (https://github.com/carlessst/pronostic-laliga; ús personal)"
for url in ("https://www.futbolfantasy.com/laliga/lesionados", "https://www.futbolfantasy.com/laliga/sancionados"):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    body = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace")
    i = body.find('class="teamsection')
    print("TEAMSEC", url, repr(re.sub(r"\s+", " ", body[i - 300:i + 1800])))
    j = body.find('class="headerequipo')
    print("HEADER", url, repr(re.sub(r"\s+", " ", body[j - 200:j + 700])))
    k = body.find('class="jugador"', i)
    print("ELEM", url, repr(re.sub(r"\s+", " ", body[k - 2500:k + 900])))
    print("COUNTS", body.count('class="jugador"'), body.count('teamsection'), len(re.findall(r'prob-\d+', body)))
