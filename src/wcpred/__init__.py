"""wcpred: probabilistic FIFA World Cup match prediction on free public data.

Pipeline stages:
    data      -> download + clean international match results
    features  -> Elo ratings and pre-match form features (no leakage)
    models    -> Dixon-Coles bivariate Poisson goal model + W/D/L classifier
    ensemble  -> blend the two and attach a confidence score with warnings
    evaluate  -> walk-forward backtest on past World Cups
    simulate  -> Monte Carlo tournament simulation
    explain   -> SHAP-based human-readable reasons
"""

__version__ = "0.1.0"
