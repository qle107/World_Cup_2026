# World Cup 2026 match prediction

A probabilistic engine that predicts international football match outcomes and
simulates the 2026 World Cup, built on free historical data. It forecasts win,
draw, and loss probabilities, an expected scoreline, expected goals, clean-sheet
and both-teams-to-score chances, the most likely scorelines, a confidence score
with explicit warnings when the model is unsure, and tournament progression
probabilities. Every prediction comes with ranked reasons.

The design favours calibrated probabilities over point predictions, because
football carries real randomness. The aim is a forecast that is honest about its
own uncertainty rather than one that sounds confident.

## What is in scope

This repository is the working core, trained only on data that is free and
reproducible: every international result since 1872, goalscorers, and
penalty shootouts from the public martj42 dataset. From that it builds Elo
ratings, a Dixon-Coles bivariate Poisson goal model, a gradient-boosting
classifier, an ensemble, a walk-forward backtest, a Monte Carlo tournament
simulator, SHAP explanations, and a dashboard.

Some items from the original brief need paid feeds or live infrastructure
(player fitness, jet lag, news sentiment, real-time lineup APIs, streaming
retraining). Those are out of scope here. The code is structured so they can be
added later behind clean interfaces, but nothing in this repo pretends to use
data it does not have.

## Quickstart

Requires Python 3.10 or newer.

The fastest path: one command fetches the latest data, tunes and trains the
model, then opens the dashboard.

```bash
pip install -e .
python main.py            # add --fast to skip tuning, --no-refresh to use cached data
```

Or run the stages individually:

```bash
pip install -e .                              # install the package and dependencies
python scripts/run_pipeline.py --stage all    # download data, build features, train (a few minutes)
python scripts/predict_match.py "Brazil" "Germany"
python scripts/backtest.py                     # score the model on World Cups 2010-2022
python scripts/simulate_wc2026.py --sims 10000 # simulate the tournament
streamlit run app/dashboard.py                 # interactive dashboard
pytest                                         # run the offline test suite
```

The pipeline downloads three CSVs the first time it runs and caches them under
`data/raw/`. Re-running uses the cache; pass `--force` to refresh.

## Example

```bash
python scripts/predict_match.py "Brazil" "Germany" --report
```

prints win/draw/win probabilities, expected goals, the most likely score, a
confidence score, any warnings, and writes a full Markdown match report with
ranked reasons and likely scorers to `outputs/match_report.md`.

## Upcoming matches and live updates

The historical backbone is the martj42 dataset. It is results-only and refreshes
automatically once the cached copy passes `data.max_age_hours` (12 by default),
so matches already played in a live tournament flow into training on the next
run rather than being stuck behind a stale cache.

Predict upcoming matches:

```bash
python scripts/predict_upcoming.py                  # fixtures from the 2026 draw, offline
python scripts/predict_upcoming.py --refresh        # retrain on the latest results first
python scripts/predict_upcoming.py --source football-data --refresh
```

`--refresh` re-downloads results and retrains on every game played so far, which
is how the model learns from previous play as the tournament unfolds. Fixtures
come from the group draw (the offline default), a local CSV, or live from
football-data.org once you add a free API key. Copy `.env.example` to `.env` in
the project root and fill it in:

```
FOOTBALL_DATA_API_KEY=your_key_here
```

The app loads `.env` automatically. Alternatives: set it as a real environment
variable, or paste the key into `fixtures.api_key` in `config/config.yaml`.

For near-real-time results between the slower dataset refreshes, set
`data.use_live_results: true` in the config to also merge finished matches from
football-data.org into training. Source selection lives under `fixtures` in
`config/config.yaml`.

## Project layout

```
src/wcpred/
  config.py            configuration loading and path resolution
  data/                download, cleaning, names, upcoming fixtures (live or draw)
  features/            Elo ratings and leakage-free form features
  models/              Dixon-Coles goal model, classifier, ensemble, uncertainty
  evaluate/            metrics and walk-forward backtest
  simulate/            Monte Carlo tournament simulator
  explain/             SHAP-based reasons
  scorers.py           likely-scorer estimates from goalscorer data
  service.py           prediction service tying the models together
  pipeline.py          end-to-end build and persistence
scripts/               command-line entry points
app/dashboard.py       Streamlit dashboard
tests/                 offline unit and integration tests
config/                config.yaml and the 2026 group draw
docs/                  methodology and architecture
```

## How the prediction works

Two models look at each match from different angles and are blended:

The goal model (Dixon-Coles bivariate Poisson) estimates each team's attack and
defence strength plus a home-advantage term from recency-weighted results, then
produces a full scoreline probability matrix. Win/draw/loss, expected goals,
clean sheet, both-teams-to-score, and exact-score probabilities are all read off
that single matrix, so they are always mutually consistent.

The classifier (XGBoost, or scikit-learn HistGradientBoosting if XGBoost is not
installed) predicts win/draw/loss from engineered features: Elo gaps, recent
form, rest, head-to-head, and data volume.

The confidence score combines how decisive the prediction is, how much the two
models agree, and how much recent data each team has. When any of these is weak,
or a team is essentially unseen, the system attaches a plain-language warning.
See `docs/methodology.md` for the full detail and the known simplifications.

## Evaluation

`scripts/backtest.py` trains strictly on pre-tournament data and predicts every
match of the 2010, 2014, 2018, and 2022 World Cups, scoring an Elo baseline, the
goal model, the classifier, and the ensemble on accuracy, log loss, Brier score,
ranked probability score, and expected calibration error. It writes a metrics
table and an ensemble calibration plot to `outputs/`.

## A note on this build

This codebase was written in an environment without a runnable Python sandbox,
so it was verified by review rather than execution. Run `pytest` and the
pipeline locally to confirm everything passes on your machine; the test suite is
offline and needs no network. The 2026 group draw in
`config/wc2026_groups.yaml` reflects the reported final draw and can be edited.

## Data source and licence

International results, goalscorers, and shootouts come from the martj42
`international_results` dataset (CC0). This project is MIT licensed.
