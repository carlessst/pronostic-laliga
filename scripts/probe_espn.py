"""Sonda temporal: API pública d'ESPN (alineacions i baixes). User-Agent honest, poques peticions."""
import json
import urllib.request

UA = "pronostic-laliga/0.1 (https://github.com/carlessst/pronostic-laliga; ús personal)"
B = "https://site.api.espn.com/apis/site/v2/sports/soccer/esp.1"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


try:
    sb = get(B + "/scoreboard?dates=20261129")
    ev = sb.get("events", [])
    print("scoreboard events:", len(ev), [e.get("name") for e in ev[:3]])
    if ev:
        s = get(B + f"/summary?event={ev[0]['id']}")
        print("summary keys:", list(s.keys()))
        ro = s.get("rosters", [])
        if ro:
            p = ro[0].get("roster", [])
            print("roster n:", len(p), "example:", json.dumps(p[0])[:400] if p else None)
        print("injuries:", json.dumps(s.get("injuries"))[:600])
    t = get(B + "/teams/83/roster")
    a = t.get("athletes", [])
    print("team roster n:", len(a), "keys:", list(a[0].keys()) if a else None)
    inj = [x for x in a if x.get("injuries")]
    print("roster with injuries:", len(inj), json.dumps(inj[0]["injuries"])[:400] if inj else None)
except Exception as exc:
    print("ERROR", exc)
try:
    i = get("https://site.api.espn.com/apis/site/v2/sports/soccer/esp.1/injuries")
    print("league injuries:", json.dumps(i)[:800])
except Exception as exc:
    print("league injuries ERROR", exc)
