"""Sonda temporal: estructura de l'API pública d'ESPN. User-Agent honest, poques peticions."""
import json
import urllib.request

UA = "pronostic-laliga/0.1 (https://github.com/carlessst/pronostic-laliga; ús personal)"
S = "https://site.api.espn.com/apis/site/v2/sports/soccer"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


sb = get(S + "/esp.1/scoreboard?dates=20261129")
e = sb["events"][1]
print("EVENT", json.dumps({k: e[k] for k in ("id", "date", "name")}), json.dumps(e["competitions"][0]["competitors"][0])[:700])
s = get(S + f"/esp.1/summary?event={e['id']}")
r = s["rosters"][0]
print("ROSTER TEAM", json.dumps(r.get("team"))[:300], "keys", list(r.keys()))
for p in r["roster"][:2] + r["roster"][-2:]:
    print("PLAYER", json.dumps(p)[:1200])
print("KEYEVENTS", json.dumps(s.get("keyEvents", [])[:4])[:2500])
for lg in ("uefa.champions", "uefa.europa", "uefa.europa.conf", "esp.copa_del_rey"):
    try:
        x = get(S + f"/{lg}/scoreboard?dates=20231001-20231031&limit=500")
        ev = x.get("events", [])
        print("LEAGUE", lg, len(ev), [(v["date"], v["name"]) for v in ev[:3]])
    except Exception as exc:
        print("LEAGUE", lg, "ERROR", exc)
x = get(S + "/esp.1/scoreboard?dates=20150801-20160630&limit=1000")
print("HIST LALIGA 2015-16 events", len(x.get("events", [])))
t = get(S + "/esp.1/teams")
print("TEAMS", [(z["team"]["id"], z["team"]["displayName"]) for z in t["sports"][0]["leagues"][0]["teams"]])
