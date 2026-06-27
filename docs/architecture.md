# Architecture

## Data flow

```
raw CSVs (martj42)
      |
      v
data.ingest  ->  data.prepare  (clean, normalise names, label outcomes)
      |
      +--> features.elo     (sequential ratings, pre-match values)
      |
      +--> features.build   (Elo + form differences, leakage-free)
      |
      +--> models.poisson   (Dixon-Coles goal model)
      +--> models.classifier(gradient boosting on features)
      |
      v
service.PredictionService  (blend + uncertainty + explanations + team state)
      |
      +--> evaluate.backtest     (walk-forward scoring on past World Cups)
      +--> simulate.tournament   (Monte Carlo of the 2026 format)
      +--> explain.shap_explain  (ranked reasons)
      +--> app.dashboard         (interactive views)
```

## Module responsibilities

- `config.py`: load YAML config, resolve paths, load the group draw. Core
  modelling functions take explicit arguments rather than reading global config,
  which keeps them pure and unit-testable offline.
- `data/ingest.py`: download and cache the raw datasets.
- `data/prepare.py`: clean results, normalise names, label outcomes, recency
  weights, date filtering.
- `data/names.py`: alias table and accent-insensitive resolution of team names.
- `features/elo.py`: World Football Elo with goal-difference multiplier and
  match-importance weighting.
- `features/form.py`: per-team rolling form with shifting to prevent leakage.
- `features/build.py`: assemble match feature rows, the team-state snapshot used
  for future fixtures, and the single-fixture feature builder.
- `models/poisson.py`: Dixon-Coles goal model and all market derivations.
- `models/classifier.py`: win/draw/loss boosting classifier with calibration.
- `models/ensemble.py`: blend the two models into one payload.
- `models/uncertainty.py`: confidence score and warnings.
- `evaluate/metrics.py`: accuracy, log loss, Brier, RPS, ECE, calibration bins.
- `evaluate/backtest.py`: leakage-free walk-forward over past World Cups.
- `simulate/tournament.py`: Monte Carlo group and knockout simulation.
- `explain/shap_explain.py`: SHAP reasons with an importance fallback.
- `scorers.py`: likely-scorer estimates from goalscorer data.
- `service.py`: the prediction service and its persistence.
- `pipeline.py`: build everything and persist the service plus processed files.

## Artifacts

- `models/service.pkl`: the serialised prediction service (goal model,
  classifier, team-state snapshot, configuration).
- `data/processed/`: cleaned matches, Elo ratings, cleaned goalscorers.
- `outputs/`: backtest metrics, predictions, calibration plot, simulation table,
  match reports.

## Design choices

The goal model drives the simulator (fast Poisson sampling), while the full
ensemble with the classifier, confidence, and warnings serves single-match
predictions. Keeping these paths separate keeps the simulation fast without
giving up explanation quality where it matters.

The classifier backend is pluggable: XGBoost when present, scikit-learn
HistGradientBoosting otherwise, selected at construction time so the rest of the
code does not change.
