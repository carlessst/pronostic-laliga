"""Sonda temporal: què dona el pla gratuït d'API-Football per a LaLiga (no imprimeix la clau)."""
import json
import os
import urllib.request

KEY = os.environ.get("API_FOOTBALL_KEY", "")
print("key present:", bool(KEY), "len", len(KEY))


def get(path):
    req = urllib.request.Request("https://v3.football.api-sports.io/" + path, headers={"x-apisports-key": KEY})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


s = get("status")
print("STATUS", json.dumps(s.get("response", {}).get("subscription")), json.dumps(s.get("response", {}).get("requests")), s.get("errors"))
for season in (2026, 2025):
    lg = get(f"leagues?id=140&season={season}")
    print("LEAGUE", season, lg.get("errors"), json.dumps([x.get("seasons") for x in lg.get("response", [])])[:500])
    inj = get(f"injuries?league=140&season={season}")
    r = inj.get("response", [])
    print("INJURIES", season, "errors", inj.get("errors"), "results", inj.get("results"), "paging", inj.get("paging"))
    for x in r[:3] + r[-3:]:
        print("  ", json.dumps({"player": x["player"]["name"], "type": x["player"].get("type"), "reason": x["player"].get("reason"),
                                "team": x["team"]["name"], "date": x["fixture"]["date"], "fixture": x["fixture"]["id"]}, ensure_ascii=False))
