"""Sonda temporal: rangs de dates de l'API pública d'ESPN. User-Agent honest."""
import json
import urllib.request

UA = "pronostic-laliga/0.1 (https://github.com/carlessst/pronostic-laliga; ús personal)"
S = "https://site.api.espn.com/apis/site/v2/sports/soccer"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


for q in ("uefa.champions/scoreboard?dates=20231001-20231031", "uefa.champions/scoreboard?dates=20231003",
          "uefa.champions/scoreboard?dates=20231001-20231031&limit=100", "uefa.champions/scoreboard?dates=202310",
          "esp.copa_del_rey/scoreboard?dates=20240101-20240131", "esp.copa_del_rey/scoreboard?dates=20240117",
          "uefa.europa/scoreboard?dates=20231005", "uefa.europa.conf/scoreboard?dates=20231005",
          "esp.1/scoreboard?dates=20160101-20160131", "esp.1/scoreboard?dates=20160110",
          "uefa.champions/scoreboard?dates=20151021", "esp.super_cup/scoreboard?dates=20240111",
          "esp.copa_del_rey/scoreboard?dates=20161130"):
    try:
        x = get(f"{S}/{q}")
        ev = x.get("events", [])
        print("Q", q, len(ev), [(v["date"][:10], v["name"]) for v in ev[:4]])
    except Exception as exc:
        print("Q", q, "ERROR", exc)
