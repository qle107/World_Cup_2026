# Methodology

This document describes how each part of the model works, the assumptions it
makes, and where it deliberately simplifies.

## Data

The source is the martj42 `international_results` dataset: every international
men's match since 1872 with date, teams, score, tournament, venue, and a neutral
flag, plus companion files for goalscorers and shootouts. Cleaning parses dates,
coerces the neutral flag to a boolean, drops rows with missing scores, and
labels each match as a home win, draw, or away win.

Team names are normalised so that the spellings used by FIFA and news sources
map onto the dataset. Names are also matched case- and accent-insensitively, so a
group draw typed without diacritics still resolves to the right team.

The modelling window starts in 1994 by default (configurable). Older history is
kept on disk but falls outside the training window, and recency weighting further
discounts the distant past.

The cached dataset refreshes on its own once it ages past a configurable limit,
so during a live tournament the results of matches already played are picked up
and trained on at the next run. For near-real-time updates, finished matches can
also be pulled from football-data.org and merged into training, and upcoming
fixtures can be fetched from the same source or generated from the group draw.
Because there is no single free feed for every signal in the original brief, the
model trains on what is reliably available (results) and treats richer live
inputs as optional add-ons rather than load-bearing dependencies.

## Elo ratings

Ratings follow the World Football Elo conventions. The expected score uses the
standard logistic of the rating difference plus a home-advantage term that is
switched off at neutral venues. Updates apply a goal-difference multiplier so a
heavy win moves ratings more than a narrow one, and a per-match importance weight
so a World Cup match counts for more than a friendly. Running the engine over the
match table in date order records each side's rating before the match, which is
what makes the rating safe to use as a feature.

A simple parametric draw model turns an Elo expected score into win/draw/loss
probabilities for the baseline. Draw probability peaks for even matches and
shrinks toward lopsided ones. This baseline exists mainly for comparison in the
backtest; the goal model and classifier are the primary forecasters.

## Features

Each match becomes two team-perspective rows, and rolling statistics are shifted
by one appearance so a team's current match never contributes to its own
pre-match features. The feature set is mostly home-minus-away differences: Elo
gap and levels, Elo win expectancy, form over the last five and ten matches,
goals for and against, win rate, rest days, head-to-head record, the neutral
flag, and a count of recent matches for each side. Debut or sparse teams receive
neutral default values, so a single missing history never produces an empty row.

Head-to-head is built in date order from prior meetings only, so it carries no
leakage either.

## Goal model: Dixon-Coles bivariate Poisson

Each match contributes two observations: the home team's goals and the away
team's goals. A recency-weighted Poisson regression estimates a latent attack and
defence strength for every team plus a single home-advantage coefficient. Ridge
shrinkage identifies the many team parameters and maps rare teams toward a
neutral, league-average profile, which is the behaviour we want for cold starts.

Independent Poisson scoring slightly misprices low scores, where real results
show dependence between the two teams' goals. The Dixon-Coles correction adds a
single parameter, rho, that adjusts the four low-score cells (0-0, 1-0, 0-1,
1-1). It is estimated by a one-dimensional weighted maximum likelihood holding
the fitted means fixed.

For any fixture the model produces a scoreline probability matrix. Win, draw, and
loss, expected goals, clean sheet, both-teams-to-score, over/under, and the most
likely exact score are all derived from that one matrix, so the outputs never
contradict each other.

## Classifier

A gradient-boosting classifier predicts win/draw/loss from the engineered
features. XGBoost is used when available, with scikit-learn's
HistGradientBoosting as a drop-in fallback so the project runs without the
optional dependency. Probabilities can be isotonically calibrated on internal
cross-validation. The uncalibrated full-data model is kept for SHAP.

## Ensemble and confidence

The goal model and classifier win/draw/loss probabilities are blended with
configurable weights. The confidence score is a weighted combination of three
signals:

- sharpness: one minus the normalised entropy of the blended distribution, so a
  decisive forecast scores higher than a three-way guess.
- agreement: one minus the total-variation distance between the two models.
- data sufficiency: whether both teams clear a recent-match threshold.

Warnings are raised independently of the score. The system warns when either
team is a cold start or has sparse recent data, when the two models disagree
beyond a threshold, when there is no clear favourite, and when overall confidence
is low. A low-confidence prediction is therefore never presented as if it were
solid.

## Backtest

For each of the 2010, 2014, 2018, and 2022 World Cups, the models are trained
only on matches up to the day before the tournament. Elo and form features for
the tournament matches are computed sequentially over the full history, so
in-tournament form is reflected without ever using a match's own result. Four
methods are scored side by side on accuracy, log loss, Brier score, ranked
probability score, and expected calibration error, both per tournament and pooled
across all four.

Ranked probability score is included because it rewards being close on the
ordered home/draw/away scale, which suits football outcomes.

## Tournament simulation

The simulator runs the 48-team format: twelve groups of four, with the top two of
each group and the eight best third-placed teams advancing to a round of 32.
Group matches are sampled as full scorelines from the goal model, which is
necessary for goal-difference tie-breaks. Group ranking uses points, then goal
difference, then goals scored, then a random draw. The eight best third-placed
teams are chosen by points, goal difference, then goals scored.

Knockout matches are resolved from the goal model's win/draw/win probabilities,
with draws decided by a strength-weighted shootout. Host nations receive the
home-advantage term in group matches; knockout matches are treated as neutral.

Known simplification: the round of 32 is filled by seeding the 32 qualifiers
(group winners, then runners-up, then best third-placed teams, each ordered by
group performance) into a standard single-elimination bracket. This is a faithful
model of how hard each team's path is, but it does not reproduce FIFA's exact
slot-allocation table, where the bracket position of third-placed teams depends
on which specific groups they came from. The effect on title probabilities is
second order relative to team strength, and the official table can be encoded
later if exact bracketing matters.

## Likely scorers

With no official 2026 team sheets in the free data, scorer estimates are
squad-agnostic. For a team, recently active scorers are ranked by their share of
the team's recent goals; that share times the match expected goals gives an
expected contribution, and the anytime-scorer probability follows a Poisson tail.
Treat these as indicative rather than lineup-aware.

## Explanations

SHAP TreeExplainer attributes a prediction to its features when the boosting
backend supports it, producing ranked positive and negative factors for the
chosen outcome. When the backend is not supported, a signed feature-importance
heuristic is used instead, so the explanation never fails.
