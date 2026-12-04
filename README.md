# Pronòstic LaLiga

Web personal amb prediccions probabilístiques dels partits de LaLiga. Cost zero: dades gratuïtes,
GitHub Actions i GitHub Pages.

- **Model principal:** Dixon–Coles amb ponderació temporal (semivida triada a validació),
  comparat amb freqüències, Elo, Poisson i, si hi ha quotes, el mercat.
- **Sortides:** matriu de marcadors → 1X2, doble oportunitat, més/menys gols, marquen tots dos,
  porteria a zero i marcadors més probables.
- **Prediccions immutables:** cada versió es guarda a `data/predictions/<partit>/<instant>.json`
  i no es modifica mai. L'oficial és l'última calculada com a mínim 24 h abans.
- **Pestanyes:** Partits, Encerts (historial real d'encerts i errors i fiabilitat vista), Classificació,
  Com funciona (algorisme explicat amb un exemple), Rendiment (backtest) i Metodologia.
- **Avaluació:** backtest walk-forward sense data leakage (log loss, Brier, RPS, calibratge) i
  avaluació de les prediccions reals a mesura que es juguen els partits.

Disseny: `docs/superpowers/specs/2026-12-04-laliga-predictor-design.md` ·
Pla: `docs/superpowers/plans/2026-12-04-laliga-predictor.md`

## Posar-ho en marxa

1. Crea un repositori nou a GitHub i puja-hi aquest codi.
2. A **Settings → Pages**, a *Build and deployment*, tria **Source: GitHub Actions**.
3. A **Actions**, executa manualment *Actualitzar prediccions i web* (amb `backtest: always` la primera vegada).
   La primera execució descarrega l'històric des del 2005/06 i tarda uns minuts.
4. A partir d'aquí s'executa sola cada 6 hores. La web queda a `https://<usuari>.github.io/<repositori>/`.

> GitHub Pages gratuït requereix repositori públic. Per a un repositori privat, es pot desplegar
> la carpeta `_site` a Cloudflare Pages (també gratuït) canviant el pas de desplegament.

## En local

```bash
pip install -r requirements.txt
python -m pytest -q
python -m predictor.pipeline            # descarrega dades, prediu i genera _site/
python -m http.server -d _site 8000     # obre http://localhost:8000
```

Opcions: `--now 2026-10-07T06:00Z` (simular un instant), `--offline` (només dades ja descarregades),
`--backtest always|never|auto`.

## Estructura

```
predictor/ingest/    connectors (Football-Data.co.uk, openfootball) i fusió de fonts
predictor/teams.py   noms canònics d'equip (si apareix un nom nou, afegeix-lo aquí)
predictor/models/    freqüències, Elo, Poisson, Dixon–Coles
predictor/markets.py matriu de marcadors i mercats derivats
predictor/predict.py prediccions versionades
predictor/backtest.py, evaluate.py   avaluació
predictor/site/      generador de la web (Jinja2 + SVG)
site/                plantilles i CSS
data/                dades descarregades, prediccions i informes (es guarden al repositori)
```

Si un nom d'equip no és a `predictor/teams.py`, el partit no es publica i l'avís queda a
`data/processed/errors.json`.

## Fonts

- [Football-Data.co.uk](https://www.football-data.co.uk/) — resultats, tirs i quotes.
- [openfootball/football.json](https://github.com/openfootball/football.json) — calendari i resultats (domini públic).
- [Understat](https://understat.com/) via l'arxiu públic de [worldfootballR_data](https://github.com/JaseZiv/worldfootballR_data) — xG 2014/15–2024/25 (`data/external/understat_xg.csv`).
- [availability-data](https://github.com/withqwerty/availability-data) — convocatòries 2015/16–2025/26 (Transfermarkt) per mesurar l'efecte de les baixes (`data/external/absences_history.csv`).
- API pública d'ESPN — convocatòries i targetes de la temporada actual i calendari de Champions, Europa League, Conference, Copa i Supercopa.
- [Wikipedia](https://en.wikipedia.org/) (API de MediaWiki) — URL dels escuts (s'enllacen, no es copien; cau a `data/processed/crests.json`).

Ús exclusivament personal; sense relació amb LaLiga ni amb cap club.
