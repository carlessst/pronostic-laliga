# Predictor LaLiga — pla d'implementació

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Web estàtica personal que publica prediccions probabilístiques i avaluades de LaLiga, generada cada 6 h per GitHub Actions a cost zero.

**Architecture:** Paquet Python `predictor` (ingestió → normalització → models → prediccions immutables → avaluació) i generador de web estàtica amb Jinja2 + SVG. Dades i prediccions es guarden al repositori (git = auditoria). GitHub Actions executa el pipeline i desplega a GitHub Pages.

**Tech Stack:** Python 3.11+, pandas, numpy, scipy, Jinja2, pytest. Sense JS framework.

**Spec:** `docs/superpowers/specs/2026-12-04-laliga-predictor-design.md`

## Global Constraints

- Cost zero; cap API de pagament; cap clau secreta necessària.
- Fonts: Football-Data.co.uk (principal, `https://www.football-data.co.uk/mmz4281/{YYZZ}/SP1.csv` i `https://www.football-data.co.uk/fixtures.csv`), openfootball `football.json` (`https://raw.githubusercontent.com/openfootball/football.json/master/{YYYY-YY}/es.1.json`, desenvolupament i reserva).
- Totes les dates internes en UTC (`kickoff_utc`); openfootball dóna hora local Europe/Madrid; Football-Data dóna hora del Regne Unit (Europe/London).
- 1X2 = resultat al final del temps reglamentari.
- Probabilitats: suma 1 ± 1e-8, cap negativa. Matriu de gols 0..10 per equip.
- Prediccions immutables: mai s'edita ni s'esborra un fitxer de `data/predictions/`.
- Quotes: només benchmark (probabilitats normalitzades sense marge), mai input del model.
- Interfície en català; hora mostrada Europe/Madrid; sense «segur», «fix», «100 %».
- Mètrica principal: log loss 1X2.

## Review Focus

1. Nom d'equip desconegut en una font → el pipeline no inventa l'equip: registra l'error i no publica prediccions noves per a aquell partit (test a Task 2).
2. Equip ascendit sense historial recent → el model dóna una predicció raonable (prior d'equip ascendit), no un error ni probabilitats extremes (test a Task 4).
3. Partit ajornat (canvi de data) → mateix `fixture_id`, la predicció antiga es conserva i se'n genera una de nova (test a Task 6).
4. Execució repetida sense dades noves → no es crea cap fitxer de predicció nou (idempotència, test a Task 6).
5. Font caiguda (Football-Data no respon) → el pipeline continua amb openfootball/dades en cache i la web mostra l'antiguitat de les dades (test a Task 8).

---

### Task 1: Esquelet, equips canònics i esquema de partits

**Files:**
- Create: `pyproject.toml`, `predictor/__init__.py`, `predictor/teams.py`, `predictor/schema.py`, `tests/test_teams.py`

**Interfaces:**
- Produces: `canonical_team(name: str) -> str` (llança `UnknownTeamError`); `TEAM_ALIASES: dict[str, str]`; `MATCH_COLUMNS: list[str]` = `["fixture_id","season","kickoff_utc","home","away","home_goals","away_goals","status","source","home_shots","away_shots","home_sot","away_sot","odds_home","odds_draw","odds_away"]`; `make_fixture_id(season: str, home: str, away: str) -> str` (slug `2026-27_real-madrid_fc-barcelona`).

- [ ] Test: `canonical_team("Ath Madrid") == canonical_team("Club Atlético de Madrid") == "Atlético de Madrid"`; `canonical_team("Espanol") == "Espanyol"`; `canonical_team("Desconegut FC")` llança `UnknownTeamError`; `make_fixture_id("2026-27","Real Madrid","FC Barcelona") == "2026-27_real-madrid_fc-barcelona"`.
- [ ] Implementar; àlies per a tots els equips de les temporades d'openfootball 2012-13..2026-27 i noms Football-Data.
- [ ] Test que cada nom d'equip dels fitxers openfootball descarregats es resol.
- [ ] Commit.

### Task 2: Ingestió (openfootball + Football-Data)

**Files:**
- Create: `predictor/ingest/openfootball.py`, `predictor/ingest/football_data.py`, `predictor/ingest/merge.py`, `tests/fixtures/*.json|csv`, `tests/test_ingest.py`

**Interfaces:**
- Produces: `parse_openfootball(raw: dict, season: str) -> pd.DataFrame[MATCH_COLUMNS]`; `parse_football_data(csv_text: str, season: str) -> pd.DataFrame`; `parse_fixtures_csv(csv_text: str, season: str) -> pd.DataFrame` (només `Div == "SP1"`); `merge_sources(frames: list[pd.DataFrame]) -> tuple[pd.DataFrame, list[str]]` (prioritat Football-Data > openfootball per `fixture_id`; retorna errors); `download(url: str, dest: Path) -> bool` (no llança si falla).
- `status` ∈ `{"played","scheduled"}`; score en format llista `[h, a]` o dict `ft` acceptats; dict buit / `None` → scheduled.

- [ ] Tests: hora `"21:00"` del 2026-09-20 (Madrid) → `2026-09-20T19:00Z`; Football-Data `Date="20/09/2026", Time="20:00"` → `19:00Z`; data sense hora → 12:00 local; nom desconegut → fila exclosa i error retornat; merge prioritza Football-Data i conserva quotes `AvgH/AvgD/AvgA` (o `B365*` si no hi són).
- [ ] Implementar i passar tests. Commit.

### Task 3: Mercats derivats de la matriu

**Files:** Create `predictor/markets.py`, `tests/test_markets.py`

**Interfaces:**
- Produces: `score_grid(lam_h: float, lam_a: float, rho: float = 0.0, max_goals: int = 10) -> np.ndarray` (11×11, normalitzada, correcció Dixon–Coles τ); `derive_markets(grid: np.ndarray) -> dict` amb claus `p_home,p_draw,p_away,p_1x,p_x2,p_12,over_{0.5..4.5},under_{..},btts,home_clean_sheet,away_clean_sheet,top_scores` (llista de 5 `{"score":"2-1","p":float}`), `tail_mass` (massa fora del rang abans de normalitzar), `exp_home,exp_away`.

- [ ] Tests: suma de 1X2 = 1 ± 1e-8; `over_2.5 + under_2.5 == 1`; amb `rho=0` i λ=(1.5,1.0) `p_home` coincideix amb càlcul Poisson independent; `rho<0` augmenta P(0-0) i P(1-1).
- [ ] Implementar. Commit.

### Task 4: Models

**Files:** Create `predictor/models/base.py`, `baselines.py`, `elo.py`, `poisson.py`, `dixon_coles.py`, `tests/test_models.py`

**Interfaces:**
- Produces: `class Model(Protocol): name: str; fit(matches: pd.DataFrame, as_of: pd.Timestamp) -> None; predict(home: str, away: str) -> Forecast`.
- `@dataclass Forecast: p_home, p_draw, p_away: float; lam_home, lam_away: float | None; grid: np.ndarray | None`.
- `FrequencyModel()` (freqüències 1X2 dels partits anteriors a `as_of`, últimes 3 temporades).
- `EloModel(k=20, home_adv=60, init=1500, promoted_init=None)`: actualització amb multiplicador per diferència de gols; 1X2 via logística ordinal ajustada sobre l'històric (dos llindars).
  Equips nous: rating = mitjana dels 3 pitjors equips de la temporada anterior.
- `PoissonModel(half_life_days=365)` i `DixonColesModel(half_life_days=365, window_days=1460)`: paràmetres atac/defensa (restricció suma atac = 0), localia, ρ; pesos `exp(-ln2 * age/half_life)`; `scipy.optimize.minimize(L-BFGS-B)`; equip sense partits a la finestra → atac/defensa = mitjana dels equips ascendits anteriors (o −0,2/+0,2 si no n'hi ha).
- Només usar files amb `kickoff_utc < as_of` i `status == "played"` (anti-leakage).

- [ ] Tests: cap model veu partits ≥ `as_of` (test amb partit futur absurd 50-0 que no ha de canviar el resultat); equip ascendit dóna probabilitats a (0.05, 0.9); equip fort sintètic té `p_home` > equip feble; DC recupera paràmetres aproximats en dades simulades (atac fort > 0).
- [ ] Implementar. Commit.

### Task 5: Mètriques i backtest walk-forward

**Files:** Create `predictor/evaluate.py`, `predictor/backtest.py`, `tests/test_evaluate.py`, `tests/test_backtest.py`

**Interfaces:**
- Produces: `log_loss(P: np.ndarray, y: np.ndarray) -> float`, `brier(P, y) -> float` (rang 0–2), `rps(P, y) -> float` (dividit per K−1, ordre 1/X/2), `accuracy(P, y) -> float`, `calibration(P, y, bins=10) -> list[dict]` (per classe: `bin_mid, mean_p, freq, n`), `market_probs(oh, od, oa) -> np.ndarray` (normalitzat sense marge). `y` = 0 local, 1 empat, 2 visitant.
- `walk_forward(matches, model_factory: Callable[[], Model], start: str, end: str, refit_days: int = 7) -> pd.DataFrame` (una fila per partit: `fixture_id, kickoff_utc, model, p_home, p_draw, p_away, outcome`); reentrena a cada bloc de 7 dies amb `as_of` = inici del bloc.
- `summarize(preds: pd.DataFrame) -> dict` per model i per partició (`validation` 2022-07-01..2024-06-30, `test` 2024-07-01..2026-06-30, `live` ≥ 2026-07-01).

- [ ] Tests: log loss de prediccions perfectes ≈ 0 i de (1/3,1/3,1/3) = ln 3; RPS amb exemple conegut; `walk_forward` mai prediu un partit amb dades del mateix bloc.
- [ ] Implementar; executar backtest real amb openfootball i guardar `data/reports/backtest.json`. Commit.

### Task 6: Prediccions immutables

**Files:** Create `predictor/predict.py`, `tests/test_predict.py`

**Interfaces:**
- Produces: `MODEL_VERSION = "dc-1.0"`; `generate(matches, now: pd.Timestamp, horizon_days=7, out_dir=Path("data/predictions")) -> list[Path]`: per a cada partit `scheduled` amb `now < kickoff_utc <= now+horizon`, ajusta el model principal amb `as_of=now` i escriu `data/predictions/{fixture_id}/{generated_at:%Y%m%dT%H%MZ}.json` amb `fixture_id, season, home, away, kickoff_utc, generated_at, cutoff, model_version, data_version (hash sha256 de les files jugades), markets, lam_home, lam_away, grid (11×11, 6 decimals), quality {tier, reasons}`.
- No escriu si l'última versió d'aquest partit té el mateix `data_version`, `model_version` i `kickoff_utc`.
- `official_prediction(fixture_id, kickoff_utc) -> dict | None`: última versió amb `generated_at <= kickoff − 24 h`; si no n'hi ha, la primera. `closing_prediction(...)`: última amb `generated_at < kickoff`.
- Qualitat: `alta` si ambdós equips ≥ 20 partits a la finestra; `mitjana` si algun en té 5–19; `baixa` si < 5 (motius textuals en català).

- [ ] Tests: idempotència (dues crides → un fitxer); canvi de data → fitxer nou i antic intacte; mai s'escriu predicció per a partit ja començat; selecció T−24 h.
- [ ] Implementar. Commit.

### Task 7: Web estàtica

**Files:** Create `predictor/site/build.py`, `predictor/site/charts.py`, `site/templates/{base,index,match,standings,team,performance,methodology}.html`, `site/static/style.css`, `tests/test_site.py`

**Interfaces:**
- Consumes: matches CSV, prediccions (Task 6), `backtest.json` (Task 5), `evaluate.summarize`.
- Produces: `build_site(data_dir: Path, out_dir: Path, now: pd.Timestamp) -> None` → `index.html`, `partit/{fixture_id}.html`, `classificacio.html`, `equip/{slug}.html`, `rendiment.html`, `metodologia.html`, `style.css`.
- `charts.py`: `bar_1x2(p_home, p_draw, p_away) -> str`, `score_heatmap(grid, home, away, max_goals=5) -> str`, `calibration_plot(bins) -> str`, `line_chart(points: list[tuple[str,float]]) -> str` — SVG amb `<title>`/text alternatiu.
- Inici: pròxims partits (amb predicció oficial) i resultats recents amb la predicció que hi havia (encert/error visible). Fitxa: 1X2, gols esperats, mapa de calor, mercats, forma últims 5, historial de versions, qualitat, «calculat el …». Rendiment: taula models × particions, calibratge, comparació amb mercat. Peu: antiguitat de les dades.

- [ ] Tests: genera tots els fitxers amb dades mínimes; la fitxa conté els percentatges amb coma decimal; cap pàgina conté «segur», «fix» ni «100 %»; HTML amb `lang="ca"`.
- [ ] Implementar; revisar visualment amb captura. Commit.

### Task 8: Pipeline CLI, GitHub Actions i README

**Files:** Create `predictor/pipeline.py`, `.github/workflows/pipeline.yml`, `README.md`, `tests/test_pipeline.py`

**Interfaces:**
- Produces: `python -m predictor.pipeline [--now ISO] [--offline] [--skip-backtest]`: descarrega fonts (temporades 2012-13..actual) a `data/raw/`, normalitza a `data/processed/matches.csv`, escriu `data/processed/errors.json`, genera prediccions, avalua, backtest setmanal (dilluns o si no existeix), construeix `_site/`, escriu `data/processed/status.json` (`last_success_utc`, fonts OK/KO).
- Workflow: cron `17 */6 * * *` + `workflow_dispatch`; Python 3.12; commit de `data/` amb `github-actions[bot]`; desplegament amb `actions/upload-pages-artifact` + `actions/deploy-pages`.

- [ ] Test: amb `download` simulat que falla per Football-Data, el pipeline acaba bé amb openfootball i `status.json` marca la font KO.
- [ ] Executar el pipeline complet en local amb `--now 2026-09-12T00:00Z` (openfootball) i verificar la web. Commit.
