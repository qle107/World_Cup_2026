---
name: wc-quant
description: Sports-betting quant layer for the World Cup 2026 predictor. Turns model probabilities (from service.predict_fixture / backtest_predictions.csv) into betting decisions — implied-probability & vig removal, model edge / expected value, value-bet detection, Kelly stake sizing, and a bankroll backtest against bookmaker odds. Use when the user mentions odds, edge, value bet, EV, Kelly, staking, bankroll, vig/overround, closing line value (CLV), or "is this bet +EV".
---

# wc-quant: Betting Quant Layer

> This skill sits **on top of** the existing prediction stack. It never re-builds the
> models. It consumes the probabilities they already produce and turns them into
> staking decisions. The model answers "who wins"; this skill answers "should I bet,
> and how much".

## 0. When this fires (and when it does not)

Fire on: odds, decimal/American/fractional odds, implied probability, vig / juice /
overround, edge, expected value (EV), value bet, Kelly / fractional Kelly, stake /
bankroll / unit sizing, closing line value (CLV), ROI / yield, arbitrage.

Do **not** fire for pure prediction questions ("who wins Brazil vs Germany") — that is
`scripts/predict_match.py`. This skill begins once odds enter the conversation.

## 1. Where the probabilities come from

Two sources, both already in the repo — never invent probabilities:

- **Single fixture (live):** `service.predict_fixture(home, away, neutral=...)` returns
  `pred["prob"] = {"home", "draw", "away"}`. This is the model's true probability `p`.
- **Backtest set (historical):** `outputs/backtest_predictions.csv` has columns
  `ensemble_H, ensemble_D, ensemble_A` and the realized outcome `y` (0=H,1=D,2=A).
  This is what you join odds onto for any bankroll backtest.

The model is the **edge source**. Trust it only as far as its calibration goes — always
check `outputs/calibration_ensemble.png` / `backtest_metrics.csv` before sizing real
stakes. A miscalibrated model produces fake edges.

## 2. The core math (use `odds_tools.py` in this folder — do not hand-roll)

All implemented and unit-correct in `odds_tools.py`. Import and call; don't re-derive.

1. **Decimal odds → implied prob:** `q_raw = 1 / decimal_odds`.
2. **Remove the vig** across the 1X2 market so booky probs sum to 1:
   `overround = Σ q_raw` (typically ~1.05–1.08); `q = q_raw / overround`
   (proportional method — `devig()` also offers the multiplicative/Shin variants).
   `q` is the **market's fair probability**; `overround - 1` is the bookmaker margin.
3. **Edge / EV per unit staked:** for decimal odds `d` and model prob `p`:
   `EV = p * (d - 1) - (1 - p) = p * d - 1`. Bet only when `EV > 0`, i.e. `p > 1/d`.
4. **Value test:** compare model `p` to **vig-free** `q`, not to raw `1/d`. A bet is
   "value" when `p > q` AND `EV > 0`. The first says you disagree with the market; the
   second says the price pays for it.
5. **Kelly stake (fraction of bankroll):** `f* = (p * d - 1) / (d - 1) = edge / (d - 1)`.
   **Always recommend fractional Kelly (¼ to ½)** for football — full Kelly is too
   volatile and assumes `p` is exactly right, which it never is. Cap any single stake
   (e.g. ≤5% bankroll) and floor negative `f*` to 0 (no bet).
6. **Closing Line Value:** if you have closing odds, `CLV = (close_implied - your_implied)`.
   Beating the close consistently is the only durable proof of edge — report it whenever
   closing odds are available.

## 3. Standard workflows

### A. "Is this bet +EV?" (single price)
1. Get model `p` from `predict_fixture`.
2. `devig()` the three 1X2 prices → fair `q`.
3. Report per outcome: model `p`, market `q`, raw implied `1/d`, `EV`, full-Kelly `f*`,
   and the recommended **¼-Kelly** stake in units. Flag value bets (`p > q & EV > 0`).
4. State the calibration caveat in one line (how trustworthy `p` is on backtest).

### A2. Live value card over upcoming fixtures (`scripts/value_upcoming.py`)
The batched, forward-looking version of A — the "what do I bet this week" view.
1. `python scripts/predict_upcoming.py` → `outputs/upcoming_predictions.csv` (live model probs).
2. `python scripts/value_upcoming.py --init-odds` scaffolds `data/odds/upcoming_odds.csv`
   pre-filled with the fixtures; the user fills in **current** decimal odds.
3. `python scripts/value_upcoming.py` prints a value-bet card (fixture, side, odds, model %,
   market %, EV %, ¼-Kelly stake) sorted by EV, and writes `outputs/value_upcoming.csv`.
   This is the LIVE counterpart to the historical bankroll backtest (B).

### B. Value-bet bankroll backtest
1. Load `outputs/backtest_predictions.csv`.
2. Join a closing-odds table (`date, home, away, odds_H, odds_D, odds_A`). If the user
   has no odds file, say so — **do not fabricate odds**; offer to scaffold the CSV schema.
3. For each match/outcome compute EV; place ¼-Kelly stakes on +EV outcomes; track bankroll.
4. Report **ROI / yield** (profit ÷ total staked), bet count, hit rate, max drawdown, and
   final bankroll. Yield, not accuracy, is the bottom line. `simulate_bankroll()` does this.
5. Sanity gate: if ROI is positive only on <30 bets, label it noise, not edge.

Runner: `scripts/value_backtest.py` (default odds `data/odds/closing_odds.csv`). Use
`--compare-methods` to run all four models (ensemble/elo/goal_model/classifier) with
identical settings and print a yield table — this is the real test of whether the ensemble
beats the Elo baseline *against the market*, not just on log-loss. Recommended for thin
WC data: `--kelly 0.25 --min-ev 0.03 --devig shin`.

### C. Calibration → trust check
Before any real-money recommendation, summarize `backtest_metrics.csv` (log-loss, Brier,
calibration) and the ensemble vs Elo break-even noted in project memory. If the model only
breaks even with Elo, say plainly that the betting edge is unproven on current data.

## 3b. Lineup-driven probabilities (`scripts/analyze_lineup.py`)

When the user has starting XIs, sharpen the probability `p` *before* the betting math by
running the lineup-aware neural model instead of (or alongside) `predict_fixture`.

1. Fetch the XIs: inline `--home-xi/--away-xi`, a manual `--lineups` CSV
   (`data/lineups/manual_xi.csv`, the free live source), or `--live` (football-data,
   ~1h pre-kickoff, paid tier). Names resolve to StatsBomb ids by token-subset match.
2. Output: Elo prior vs lineup-adjusted W/D/L, a **team lineup score** (win-prob lift from
   the XI), and **per-player scores** (leave-one-out Δ own win prob). `--odds H D A` turns
   the adjusted probabilities straight into a value bet via `odds_tools`.
3. `--player-ratings` exports `models/player_ratings.csv` (global embedding-derived rating).

**Critical honesty caveat:** the current model is regularised to sit near the Elo prior, so
per-player scores are ~0 and the team "lift" is mostly a constant average-residual bias —
especially when coverage is low (the tool warns under 60%). Do NOT present lineup-adjusted
probabilities as a real edge until the model carries player signal. The fix is club
pretraining: `python -m wcpred.data.statsbomb --clubs` then `python scripts/train_neural.py`
(see CLUB_COMPETITIONS). Tactics/formation are reported as context only — the model pools
each XI by masked mean and is formation-invariant, so a tactical effect needs a positional
model (future work), not a claim the current numbers already reflect it.

## 4. Hard rules (do not violate)

- **Never invent odds or probabilities.** Pull `p` from the service/CSV; require real odds
  from the user. Missing data → ask or scaffold, never simulate a number silently.
- **Vig-free comparison only.** Comparing `p` to raw `1/d` overstates edge by the margin.
- **Fractional Kelly by default**, single-stake cap, no-bet floor at `f*<=0`.
- **Yield over accuracy.** A 40%-accurate model can be profitable; a 60%-accurate one can
  bleed. Always report ROI and bet count together.
- **Calibration gates sizing.** Surface the calibration caveat every time you size a stake.
- This is modeling/education for the user's own project — present analysis, not betting
  advice, and never imply guaranteed profit.

## 5. Files

- `odds_tools.py` (this folder) — `devig`, `expected_value`, `kelly_fraction`,
  `value_bets`, `simulate_bankroll`. Pure functions, no deps beyond numpy/pandas.
- Inputs: `service.predict_fixture(...)`, `outputs/backtest_predictions.csv`.
- The user supplies odds as a CSV: `date,home,away,odds_H,odds_D,odds_A` (decimal).
