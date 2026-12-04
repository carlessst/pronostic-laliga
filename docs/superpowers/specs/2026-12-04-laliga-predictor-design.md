# Predictor LaLiga — disseny

Data: 2026-12-04 · Basat en l'«Estudi de viabilitat — Predictor avançat de partits de futbol» (v1.0).

## 1. Intenció i per què

Web personal de predicció de partits de LaLiga, feta des de zero, amb qualitat professional.
El criteri principal és la **qualitat probabilística** (probabilitats calibrades, avaluades sense
data leakage), no l'aparença de precisió. Ús exclusivament personal. **Cost zero**: cap API de pagament.

## 2. Objectius, no-objectius, anti-objectius

**Objectius (v1)**
- Pipeline diari automàtic: dades → ratings → model → prediccions → web publicada.
- Per a cada partit: matriu de marcadors P(i, j) i, derivats de forma coherent, 1X2, doble oportunitat,
  més/menys de 0,5–4,5 gols, ambdós marquen, porteria a zero, top 5 marcadors i gols esperats.
- Prediccions **immutables i versionades** (generated_at, cutoff, model_version, data_version).
- Pàgines: Inici (partits pròxims i recents), Fitxa de partit, Classificació, Equips, Rendiment, Metodologia.
- Backtest walk-forward reproduïble amb baselines; pàgina de rendiment amb log loss, Brier, RPS,
  accuracy i calibratge, separant historial de backtest i prediccions prospectives reals.
- Mobile-first, accessible (colors acompanyats de text, taules amb teclat, contrast).

**No-objectius (v1)**: altres competicions; alineacions i lesions (no hi ha font gratuïta amb històric);
tàctica/esdeveniments; comptes d'usuari; panell d'administració; apostes.

**Anti-objectius** (seria un fracàs encara que funcionés):
- Fer servir informació posterior al moment de la predicció (leakage).
- Sobreescriure una predicció ja publicada o amagar errors.
- Termes com «segur», «fix», «100 %» o una «confiança %» inventada.
- Afegir complexitat (boosting, xG…) que no millori el baseline en validació cronològica.

## 3. Restriccions

- Zero cost: GitHub Actions + hosting estàtic gratuït.
- Fonts gratuïtes:
  - **Football-Data.co.uk** (principal): CSV per temporada (resultats, tirs, tirs a porta, córners, targetes,
    quotes) i `fixtures.csv` per als pròxims partits.
  - **Understat** (fase 2): xG per partit des del 2014/15, via scraping lleuger i respectuós.
  - **openfootball/espana** (GitHub): font de desenvolupament i de reserva per a resultats/calendari.
- L'entorn de desenvolupament de Claude només arriba a GitHub: el codi es desenvolupa i es prova amb
  openfootball i dades de prova; la descàrrega real de Football-Data/Understat corre a GitHub Actions.
- Termes de les fonts: ús personal, baixa freqüència, atribució a la pàgina de metodologia.

## 4. Enfocaments considerats

| Enfocament | Pros | Contres |
|---|---|---|
| **1. Web estàtica generada per GitHub Actions** ✅ triat | Gratuït, sense servidor, URL per partit, historial auditable a git, mateix patró que el predictor del Mundial | Sense càlcul en viu al servidor |
| 2. Flask/FastAPI + SQLite en hosting gratuït | Backend real, més fidel a l'arquitectura de l'estudi | Hosts gratuïts s'adormen i perden disc; més manteniment |
| 3. Streamlit local | El més ràpid | Ni professional ni còmode al mòbil |

Triat per Charly: **1**.

## 5. Disseny

### 5.1 Estructura del repositori
```
predictor/            paquet Python
  ingest/             connectors: football_data.py, openfootball.py, understat.py (fase 2)
  normalize.py        noms canònics d'equip (taula de mapatge), dates UTC, validació
  ratings/elo.py      Elo amb avantatge de local i ajust per diferència de gols
  models/             baselines.py, poisson.py, dixon_coles.py
  markets.py          derivats de la matriu de marcadors
  predict.py          genera prediccions versionades
  evaluate.py         log loss, Brier, RPS, accuracy, calibratge
  backtest.py         walk-forward
  site/build.py       genera la web (Jinja2) a partir de JSON
data/
  raw/                CSV/JSON originals tal com arriben (amb hash)
  processed/          partits normalitzats (CSV)
  predictions/        un JSON per predicció, append-only (mai s'edita)
  reports/            resultats de backtest i avaluació
site/templates, site/static
tests/
.github/workflows/    pipeline.yml (programat), pages.yml (desplegament)
```

### 5.2 Model
- **Baselines**: freqüències de LaLiga amb localia; Elo + regressió logística ordinal; Poisson independent.
- **Model principal**: Dixon–Coles (atac, defensa, avantatge de local, correcció ρ per a marcadors baixos)
  amb **ponderació temporal exponencial**; semivida ajustada només als folds de validació.
- Elo s'utilitza com a baseline i com a prior per a equips ascendits amb poca mostra.
- Combinació (p. ex. Dixon–Coles + Elo) només si millora log loss en validació i es confirma en test.
- Quotes de Football-Data: **només com a benchmark** (probabilitats normalitzades sense marge), mai com a input.
- Matriu de gols 0–10 per equip; massa residual reportada; sumes = 1 ± 1e-8.

### 5.3 Backtest
- Ordenat per hora de començament. Escalfament des del 2005/06; validació 2022/23–2023/24;
  test bloquejat 2024/25–2025/26; 2026/27 prospectiu.
- A cada jornada: reentrenar només amb partits anteriors; partits simultanis no es veuen entre ells.
- Mètrica principal: log loss 1X2. Promoció d'un model només si millora el baseline Dixon–Coles.

### 5.4 Calendari d'execució (GitHub Actions)
- Cada 6 h: descarregar dades, ingerir resultats, generar prediccions per als partits dels pròxims 7 dies.
- Cada execució crea una nova versió només si han canviat les dades o el model; la predicció **oficial**
  és l'última generada abans de T−24 h; la de tancament és l'última abans del xiulet inicial.
- Després del partit: avaluar i actualitzar la pàgina de rendiment. Commit automàtic de `data/` = auditoria.
- Si falla una font: no publicar res nou per a aquell partit i mostrar l'antiguitat de les dades.

### 5.5 Web
- HTML pre-renderitzat amb Jinja2, CSS propi, JavaScript mínim; gràfics en SVG generat (sense dependències
  pesades). Idioma de la interfície: català. Hora mostrada: Europe/Madrid.
- Fitxa: barra 1X2, gols esperats, mapa de calor de marcadors, mercats derivats, forma (últims 5/10),
  evolució Elo, historial de versions de la predicció, indicador de qualitat de dades (alta/mitjana/baixa amb motiu).
- Rendiment: mètriques vs baselines i vs mercat, corba de calibratge, nombre de partits i període.

### 5.6 Fases
1. **MVP**: ingestió Football-Data + openfootball, Elo, Poisson, Dixon–Coles, backtest, web completa.
2. **Avançat**: xG d'Understat, features de forma/descans, model de boosting comparat amb ablació.
3. **Futur**: alineacions/lesions si apareix una font gratuïta fiable; altres lligues.

## 6. Decisions preses per Claude (corregibles)
- Interfície en català; hora Europe/Madrid.
- Jinja2 + SVG en lloc d'un framework JS (menys peces, web ràpida).
- Escalfament des del 2005/06 i particions de validació/test indicades a 5.3.
- Execució cada 6 h.

## 7. Deixat al constructor
- Taula de mapatge de noms d'equip entre fonts.
- Detalls de l'optimitzador de Dixon–Coles (scipy) i graella de semivides.
- Disseny visual concret, dins dels principis anteriors.

## 8. Pendent de Charly
- On viu el repositori: GitHub Pages gratuït exigeix repositori **públic**; si el vols privat, cal un altre
  hosting estàtic gratuït (p. ex. Cloudflare Pages).
