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


def fit_garch(simple_rets: np.ndarray) -> tuple[float | None, float | None, float | None]:
    """Fit a Student-t GARCH(1,1) model with convergence & stationarity guards."""
    if len(simple_rets) < 60 or float(np.std(simple_rets)) < 1e-8:
        return None, None, None
    try:
        rets_pct = simple_rets * 100.0
        am = arch_model(rets_pct, vol="Garch", p=1, q=1, dist="t", rescale=False)
        res = am.fit(disp="off", show_warning=False)
        if getattr(res, "convergence_flag", 1) != 0:
            return None, None, None

        alpha1 = float(res.params.get("alpha[1]", 0.0))
        beta1 = float(res.params.get("beta[1]", 0.0))
        if alpha1 + beta1 >= 0.999:
            return None, None, None

        cond_vol_daily_pct = float(res.conditional_volatility[-1])
        garch_ann_pct = cond_vol_daily_pct * math.sqrt(252.0)

        fcast = res.forecast(horizon=5, reindex=False)
        var_mean_pct = float(np.mean(fcast.variance.values[-1]))
        garch_5d_ann_pct = math.sqrt(max(var_mean_pct, 0.0)) * math.sqrt(252.0)

        nu = float(res.params["nu"]) if "nu" in res.params else None
        return round_opt(garch_ann_pct, 2), round_opt(garch_5d_ann_pct, 2), round_opt(nu, 2)
    except Exception:
        return None, None, None


def fit_hmm_regime(simple_rets: np.ndarray) -> tuple[str | None, dict[str, float] | None]:
    """Fit a 3-state GaussianHMM on standardized volatility features; return (relative_regime, probs)."""
    if len(simple_rets) < 120 or float(np.std(simple_rets)) < 1e-8:
        return None, None
    try:
        abs_ret = np.abs(simple_rets)
        roll5 = pd.Series(abs_ret).rolling(5, min_periods=1).mean().fillna(float(np.mean(abs_ret))).to_numpy()
        log_roll5 = np.log(roll5 + 1e-8)

        def _zscore(x: np.ndarray) -> np.ndarray:
            sd = float(np.std(x))
            if sd <= 1e-12:
                return np.zeros_like(x)
            return (x - float(np.mean(x))) / sd

        features = np.column_stack([_zscore(abs_ret), _zscore(log_roll5)])
        hmm = GaussianHMM(n_components=3, covariance_type="diag", n_iter=150, random_state=42)
        hmm.fit(features)
        if not hmm.monitor_.converged:
            return None, None

        # Order states by standardized volatility level ascending: calm < normal < stressed.
        state_vol = hmm.means_[:, 0] + hmm.means_[:, 1]
        order = np.argsort(state_vol)
        labels = ["calm", "normal", "stressed"]
        state_to_label = {int(state_idx): labels[rank] for rank, state_idx in enumerate(order)}

        probs = hmm.predict_proba(features)[-1]
        regime_probs = {
            state_to_label[i]: round(float(probs[i]), 4)
            for i in range(3)
        }
        latest_state = int(np.argmax(probs))
        return state_to_label[latest_state], regime_probs
    except Exception:
        return None, None
