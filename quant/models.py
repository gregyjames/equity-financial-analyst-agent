"""Stochastic volatility (GARCH(1,1)) and Hidden Markov regime models."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from arch import arch_model
from hmmlearn.hmm import GaussianHMM

from data import round_opt


def classify_vol_regime(ann_vol_pct: float) -> str:
    """Fallback threshold-based volatility regime classifier."""
    if ann_vol_pct < 18.0:
        return "low"
    if ann_vol_pct < 32.0:
        return "moderate"
    if ann_vol_pct < 50.0:
        return "high"
    return "extreme"


def fit_garch(simple_rets: np.ndarray) -> tuple[float | None, float | None]:
    """Fit a GARCH(1,1) model and return (annualized_vol_pct, 5d_forecast_ann_vol_pct)."""
    if len(simple_rets) < 30 or float(np.std(simple_rets)) < 1e-8:
        return None, None
    try:
        rets_pct = simple_rets * 100.0
        am = arch_model(rets_pct, vol="Garch", p=1, q=1, dist="normal", rescale=False)
        res = am.fit(disp="off", show_warning=False)
        cond_vol_daily_pct = float(res.conditional_volatility[-1])
        garch_ann_pct = cond_vol_daily_pct * math.sqrt(252.0)

        fcast = res.forecast(horizon=5, reindex=False)
        var_mean_pct = float(np.mean(fcast.variance.values[-1]))
        garch_5d_ann_pct = math.sqrt(max(var_mean_pct, 0.0)) * math.sqrt(252.0)
        return round_opt(garch_ann_pct, 2), round_opt(garch_5d_ann_pct, 2)
    except Exception:
        return None, None


def fit_hmm_regime(simple_rets: np.ndarray) -> tuple[str | None, dict[str, float] | None]:
    """Fit a 3-state GaussianHMM on returns & 5D rolling vol; return (regime, probs)."""
    if len(simple_rets) < 40 or float(np.std(simple_rets)) < 1e-8:
        return None, None
    try:
        rets_pct = simple_rets * 100.0
        roll5 = pd.Series(rets_pct).rolling(5, min_periods=1).std().fillna(float(np.std(rets_pct))).to_numpy()
        features = np.column_stack([rets_pct, roll5])
        hmm = GaussianHMM(n_components=3, covariance_type="diag", n_iter=100, random_state=42)
        hmm.fit(features)
        if not hmm.monitor_.converged:
            return None, None

        # Order states by volatility (variance of return + squared mean rolling vol) ascending.
        state_vol = hmm.covars_[:, 0, 0] + np.square(np.maximum(hmm.means_[:, 1], 0.0))
        order = np.argsort(state_vol)
        labels = ["low", "moderate", "high"]
        state_to_label = {int(state_idx): labels[rank] for rank, state_idx in enumerate(order)}

        probs = hmm.predict_proba(features)[-1]
        regime_probs = {
            state_to_label[i]: round(float(probs[i]), 4)
            for i in range(3)
        }
        latest_state = int(hmm.predict(features)[-1])
        return state_to_label[latest_state], regime_probs
    except Exception:
        return None, None
