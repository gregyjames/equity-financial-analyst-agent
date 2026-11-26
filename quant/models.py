"""Stochastic volatility (GJR-GARCH / GARCH / EWMA-VT FHS), diagnostics, backtesting, and HMM regime models."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from arch import arch_model
from hmmlearn.hmm import GaussianHMM
from scipy.stats import chi2 as _chi2, genpareto as _genpareto, norm as _norm, t as _student_t
from statsmodels.stats.diagnostic import acorr_ljungbox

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


def _fit_vol_filter_cascade(rets_pct: np.ndarray) -> dict[str, Any] | None:
    """3-tier volatility filter cascade: GJR-GARCH(1,1,1) -> GARCH(1,1) -> Variance-Targeted EWMA."""
    # Tier 1: Student-t GJR-GARCH(1,1,1)
    try:
        am = arch_model(rets_pct, vol="Garch", p=1, o=1, q=1, dist="t", rescale=False)
        res = am.fit(disp="off", show_warning=False)
        if getattr(res, "convergence_flag", 1) == 0:
            omega = float(res.params.get("omega", -1.0))
            alpha1 = float(res.params.get("alpha[1]", -1.0))
            gamma1 = float(res.params.get("gamma[1]", 0.0))
            beta1 = float(res.params.get("beta[1]", -1.0))
            persistence = alpha1 + 0.5 * gamma1 + beta1
            if (
                all(math.isfinite(x) for x in (omega, alpha1, gamma1, beta1, persistence))
                and omega > 0.0
                and alpha1 >= 0.0
                and beta1 >= 0.0
                and (alpha1 + gamma1) >= 0.0
                and persistence < 0.999
            ):
                fcast = res.forecast(horizon=5, reindex=False)
                var_1d = float(fcast.variance.values[-1, 0])
                var_mean_5d = float(np.mean(fcast.variance.values[-1]))
                if math.isfinite(var_1d) and var_1d > 0.0 and math.isfinite(var_mean_5d):
                    nu = float(res.params["nu"]) if "nu" in res.params else None
                    return {
                        "model_type": "gjr_garch_111",
                        "omega": omega,
                        "alpha1": alpha1,
                        "gamma1": gamma1,
                        "beta1": beta1,
                        "mu_1d": float(fcast.mean.values[-1, 0]),
                        "sigma_1d": math.sqrt(var_1d),
                        "cond_vol_daily_pct": float(res.conditional_volatility[-1]),
                        "var_mean_5d": max(var_mean_5d, 0.0),
                        "nu": nu,
                        "std_resid": np.asarray(res.std_resid, dtype=np.float64),
                    }
    except Exception:
        pass

    # Tier 2: Symmetric Student-t GARCH(1,1)
    try:
        am = arch_model(rets_pct, vol="Garch", p=1, o=0, q=1, dist="t", rescale=False)
        res = am.fit(disp="off", show_warning=False)
        if getattr(res, "convergence_flag", 1) == 0:
            omega = float(res.params.get("omega", -1.0))
            alpha1 = float(res.params.get("alpha[1]", -1.0))
            beta1 = float(res.params.get("beta[1]", -1.0))
            persistence = alpha1 + beta1
            if (
                all(math.isfinite(x) for x in (omega, alpha1, beta1, persistence))
                and omega > 0.0
                and alpha1 >= 0.0
                and beta1 >= 0.0
                and persistence < 0.999
            ):
                fcast = res.forecast(horizon=5, reindex=False)
                var_1d = float(fcast.variance.values[-1, 0])
                var_mean_5d = float(np.mean(fcast.variance.values[-1]))
                if math.isfinite(var_1d) and var_1d > 0.0 and math.isfinite(var_mean_5d):
                    nu = float(res.params["nu"]) if "nu" in res.params else None
                    return {
                        "model_type": "garch_11",
                        "omega": omega,
                        "alpha1": alpha1,
                        "gamma1": 0.0,
                        "beta1": beta1,
                        "mu_1d": float(fcast.mean.values[-1, 0]),
                        "sigma_1d": math.sqrt(var_1d),
                        "cond_vol_daily_pct": float(res.conditional_volatility[-1]),
                        "var_mean_5d": max(var_mean_5d, 0.0),
                        "nu": nu,
                        "std_resid": np.asarray(res.std_resid, dtype=np.float64),
                    }
    except Exception:
        pass

    # Tier 3: Variance-Targeted EWMA fallback (lambda = 0.94)
    lam = 0.94
    mu_1d = float(np.mean(rets_pct))
    sample_var = float(np.var(rets_pct, ddof=1))
    if not math.isfinite(mu_1d) or not math.isfinite(sample_var) or sample_var <= 1e-12:
        return None

    var_arr = np.empty(len(rets_pct), dtype=np.float64)
    var_arr[0] = sample_var
    for t in range(1, len(rets_pct)):
        eps_prev = float(rets_pct[t - 1]) - mu_1d
        var_arr[t] = lam * var_arr[t - 1] + (1.0 - lam) * (eps_prev * eps_prev)
    last_eps = float(rets_pct[-1]) - mu_1d
    var_next = max(lam * float(var_arr[-1]) + (1.0 - lam) * (last_eps * last_eps), 1e-12)
    sigma_arr = np.sqrt(np.maximum(var_arr, 1e-12))
    std_resid = (rets_pct - mu_1d) / sigma_arr
    return {
        "model_type": "ewma_vt_fallback",
        "omega": 0.0,
        "alpha1": 1.0 - lam,
        "gamma1": 0.0,
        "beta1": lam,
        "mu_1d": mu_1d,
        "sigma_1d": math.sqrt(var_next),
        "cond_vol_daily_pct": float(sigma_arr[-1]),
        "var_mean_5d": var_next,
        "nu": None,
        "std_resid": std_resid,
    }


def fit_garch_fhs(simple_rets: np.ndarray) -> dict[str, Any]:
    """Fit GJR-GARCH(1,1,1) / GARCH(1,1) / EWMA-VT and compute 1D & 5D FHS, diagnostics, EVT, Student-t, and Normal tail risk."""
    rets_arr = np.asarray(simple_rets, dtype=np.float64)
    rets_arr = rets_arr[np.isfinite(rets_arr)]
    if len(rets_arr) < 60 or float(np.std(rets_arr)) < 1e-8:
        return {}
    try:
        rets_pct = rets_arr * 100.0
        fit = _fit_vol_filter_cascade(rets_pct)
        if fit is None:
            return {}

        model_type = str(fit["model_type"])
        omega = float(fit["omega"])
        alpha1 = float(fit["alpha1"])
        gamma1 = float(fit["gamma1"])
        beta1 = float(fit["beta1"])
        mu_1d = float(fit["mu_1d"])
        sigma_1d = float(fit["sigma_1d"])
        nu = fit["nu"]

        garch_ann_pct = float(fit["cond_vol_daily_pct"]) * math.sqrt(252.0)
        garch_5d_ann_pct = math.sqrt(max(float(fit["var_mean_5d"]), 0.0)) * math.sqrt(252.0)

        out: dict[str, Any] = {
            "garch_model_type": model_type,
            "garch_vol": round_opt(garch_ann_pct, 2),
            "garch_5d": round_opt(garch_5d_ann_pct, 2),
            "garch_nu": round_opt(nu, 2),
        }
        if model_type == "gjr_garch_111":
            out["garch_gamma"] = round_opt(gamma1, 4)

        std_resid = np.asarray(fit["std_resid"], dtype=np.float64)
        std_resid = std_resid[np.isfinite(std_resid)]

        # Ljung-Box residual diagnostics on z_t and z_t^2
        if len(std_resid) >= 15:
            try:
                lag = min(10, max(1, len(std_resid) // 5))
                lb_z = acorr_ljungbox(std_resid, lags=[lag], return_df=True)
                lb_z2 = acorr_ljungbox(std_resid * std_resid, lags=[lag], return_df=True)
                p_z = float(lb_z["lb_pvalue"].iloc[-1])
                p_z2 = float(lb_z2["lb_pvalue"].iloc[-1])
                if math.isfinite(p_z) and math.isfinite(p_z2):
                    out["fhs_lb_z_pvalue"] = round_opt(p_z, 4)
                    out["fhs_lb_z2_pvalue"] = round_opt(p_z2, 4)
                    out["fhs_diagnostics_ok"] = bool(p_z >= 0.05 and p_z2 >= 0.05)
            except Exception:
                pass

        if sigma_1d > 0.0 and len(std_resid) >= 30:
            # 1-day FHS VaR & CVaR
            fhs_rets = mu_1d + sigma_1d * std_resid
            var_95_fhs = float(np.percentile(fhs_rets, 5.0))
            tail_95 = fhs_rets[fhs_rets <= var_95_fhs]
            cvar_95_fhs = float(np.mean(tail_95)) if len(tail_95) > 0 else var_95_fhs

            var_99_fhs = float(np.percentile(fhs_rets, 1.0))
            tail_99 = fhs_rets[fhs_rets <= var_99_fhs]
            cvar_99_fhs = float(np.mean(tail_99)) if len(tail_99) > 0 else var_99_fhs

            out["var_95_fhs_pct"] = round_opt(var_95_fhs, 2)
            out["cvar_95_fhs_pct"] = round_opt(cvar_95_fhs, 2)
            out["var_99_fhs_pct"] = round_opt(var_99_fhs, 2)
            out["cvar_99_fhs_pct"] = round_opt(cvar_99_fhs, 2)

            # 99% tail sparsity metadata
            resid_count = int(len(std_resid))
            tail_99_obs = int(len(tail_99))
            out["fhs_resid_count"] = resid_count
            out["fhs_99_tail_obs"] = tail_99_obs
            out["fhs_thin_99_tail"] = bool(tail_99_obs < 5)

            # POT/GPD EVT for smooth 99% VaR/CVaR when sample is large enough
            if resid_count >= 120:
                try:
                    losses = -std_resid
                    u = float(np.percentile(losses, 90.0))
                    exceed = losses[losses > u] - u
                    if len(exceed) >= 15:
                        xi_raw, _, beta_raw = _genpareto.fit(exceed, floc=0.0)
                        xi = float(xi_raw)
                        beta_gpd = float(beta_raw)
                        if (
                            math.isfinite(xi)
                            and math.isfinite(beta_gpd)
                            and -0.5 < xi < 0.5
                            and beta_gpd > 0.0
                        ):
                            p_u = len(exceed) / float(len(losses))
                            q_tail = 0.01
                            if p_u > q_tail:
                                ratio = p_u / q_tail
                                if abs(xi) < 1e-6:
                                    z_99 = u + beta_gpd * math.log(ratio)
                                    es_99 = z_99 + beta_gpd
                                else:
                                    z_99 = u + (beta_gpd / xi) * (ratio ** xi - 1.0)
                                    es_99 = (z_99 + beta_gpd - xi * u) / (1.0 - xi)
                                var_99_evt = mu_1d - sigma_1d * z_99
                                cvar_99_evt = mu_1d - sigma_1d * es_99
                                if (
                                    math.isfinite(var_99_evt)
                                    and math.isfinite(cvar_99_evt)
                                    and cvar_99_evt <= var_99_evt
                                ):
                                    out["var_99_evt_pct"] = round_opt(var_99_evt, 2)
                                    out["cvar_99_evt_pct"] = round_opt(cvar_99_evt, 2)
                except Exception:
                    pass

            # 5-day path-dependent FHS bootstrap recursion (n_sims=2000, fixed seed=42)
            rng = np.random.default_rng(42)
            n_sims = 2000
            horizon = 5
            sigma2 = np.full(n_sims, sigma_1d * sigma_1d, dtype=np.float64)
            cum_factor = np.ones(n_sims, dtype=np.float64)
            for _ in range(horizon):
                z_draw = rng.choice(std_resid, size=n_sims, replace=True)
                sigma_s = np.sqrt(np.maximum(sigma2, 1e-12))
                eps_s = sigma_s * z_draw
                r_s = mu_1d + eps_s
                cum_factor *= np.maximum(1.0 + r_s / 100.0, 1e-6)
                if model_type == "ewma_vt_fallback":
                    sigma2 = 0.94 * sigma2 + 0.06 * (eps_s * eps_s)
                else:
                    sigma2 = omega + (alpha1 + gamma1 * (eps_s < 0.0)) * (eps_s * eps_s) + beta1 * sigma2
            cum_ret_pct = (cum_factor - 1.0) * 100.0
            var_95_5d = float(np.percentile(cum_ret_pct, 5.0))
            tail_95_5d = cum_ret_pct[cum_ret_pct <= var_95_5d]
            cvar_95_5d = float(np.mean(tail_95_5d)) if len(tail_95_5d) > 0 else var_95_5d
            out["var_95_5d_fhs_pct"] = round_opt(var_95_5d, 2)
            out["cvar_95_5d_fhs_pct"] = round_opt(cvar_95_5d, 2)

            if nu is not None and nu > 2.05:
                scale = math.sqrt((nu - 2.0) / nu)
                q95 = float(_student_t.ppf(0.05, df=nu))
                var_95_t = mu_1d + sigma_1d * scale * q95
                es95_z = -(_student_t.pdf(q95, df=nu) / 0.05) * ((nu + q95 * q95) / (nu - 1.0)) * scale
                cvar_95_t = mu_1d + sigma_1d * es95_z
                out["var_95_student_t_pct"] = round_opt(var_95_t, 2)
                out["cvar_95_student_t_pct"] = round_opt(cvar_95_t, 2)

            q95_norm = float(_norm.ppf(0.05))
            var_95_norm = mu_1d + sigma_1d * q95_norm
            cvar_95_norm = mu_1d - sigma_1d * (float(_norm.pdf(q95_norm)) / 0.05)
            out["var_95_normal_pct"] = round_opt(var_95_norm, 2)
            out["cvar_95_normal_pct"] = round_opt(cvar_95_norm, 2)

        return out
    except Exception:
        return {}


def _ll_binom(k: int, n: int, p: float) -> float:
    if n <= 0:
        return 0.0
    if p <= 0.0:
        return 0.0 if k == 0 else -1e12
    if p >= 1.0:
        return 0.0 if k == n else -1e12
    val = 0.0
    if k > 0:
        val += k * math.log(p)
    if n - k > 0:
        val += (n - k) * math.log(1.0 - p)
    return val


def christoffersen_backtest(hits: np.ndarray, alpha: float = 0.05) -> dict[str, Any]:
    """Compute Kupiec UC, Christoffersen Markov Independence, and Conditional Coverage VaR backtest statistics."""
    h = (np.asarray(hits, dtype=np.int64).ravel() != 0).astype(np.int64)
    n_obs = int(len(h))
    n_exc = int(np.sum(h))
    if n_obs < 2:
        return {
            "n_obs": n_obs,
            "n_exceedances": n_exc,
            "exceedance_rate": round_opt(n_exc / n_obs, 4) if n_obs > 0 else 0.0,
            "kupiec_uc_stat": None,
            "kupiec_uc_pvalue": None,
            "christoffersen_ind_stat": None,
            "christoffersen_ind_pvalue": None,
            "christoffersen_cc_stat": None,
            "christoffersen_cc_pvalue": None,
        }

    exc_rate = n_exc / float(n_obs)
    lr_uc = max(0.0, -2.0 * (_ll_binom(n_exc, n_obs, alpha) - _ll_binom(n_exc, n_obs, exc_rate)))
    p_uc = float(_chi2.sf(lr_uc, df=1))

    prev_h = h[:-1]
    next_h = h[1:]
    n00 = int(np.sum((prev_h == 0) & (next_h == 0)))
    n01 = int(np.sum((prev_h == 0) & (next_h == 1)))
    n10 = int(np.sum((prev_h == 1) & (next_h == 0)))
    n11 = int(np.sum((prev_h == 1) & (next_h == 1)))
    n_trans = n00 + n01 + n10 + n11

    pi0 = n01 / float(n00 + n01) if (n00 + n01) > 0 else 0.0
    pi1 = n11 / float(n10 + n11) if (n10 + n11) > 0 else 0.0
    pi = (n01 + n11) / float(n_trans) if n_trans > 0 else 0.0

    ll_ind_null = _ll_binom(n01 + n11, n_trans, pi)
    ll_ind_alt = _ll_binom(n01, n00 + n01, pi0) + _ll_binom(n11, n10 + n11, pi1)
    lr_ind = max(0.0, -2.0 * (ll_ind_null - ll_ind_alt))
    p_ind = float(_chi2.sf(lr_ind, df=1))

    lr_cc = lr_uc + lr_ind
    p_cc = float(_chi2.sf(lr_cc, df=2))

    return {
        "n_obs": n_obs,
        "n_exceedances": n_exc,
        "exceedance_rate": round_opt(exc_rate, 4),
        "kupiec_uc_stat": round_opt(lr_uc, 4),
        "kupiec_uc_pvalue": round_opt(p_uc, 4),
        "christoffersen_ind_stat": round_opt(lr_ind, 4),
        "christoffersen_ind_pvalue": round_opt(p_ind, 4),
        "christoffersen_cc_stat": round_opt(lr_cc, 4),
        "christoffersen_cc_pvalue": round_opt(p_cc, 4),
    }


def mcneil_frey_es_test(
    returns: np.ndarray,
    var_series: np.ndarray,
    es_series: np.ndarray,
    sigma_series: np.ndarray,
) -> dict[str, Any]:
    """McNeil-Frey standardized exceedance test for Expected Shortfall on VaR breaches (H0: E[e_t] = 0)."""
    r = np.asarray(returns, dtype=np.float64).ravel()
    v = np.asarray(var_series, dtype=np.float64).ravel()
    es = np.asarray(es_series, dtype=np.float64).ravel()
    sig = np.asarray(sigma_series, dtype=np.float64).ravel()
    n = min(len(r), len(v), len(es), len(sig))
    r, v, es, sig = r[:n], v[:n], es[:n], sig[:n]

    breach = (
        np.isfinite(r)
        & np.isfinite(v)
        & np.isfinite(es)
        & np.isfinite(sig)
        & (sig > 1e-12)
        & (r < v)
    )
    n_exc = int(np.sum(breach))
    if n_exc == 0:
        return {
            "n_exceedances": 0,
            "mean_std_exceedance": None,
            "t_stat": None,
            "pvalue_two_sided": None,
            "pvalue_underest": None,
        }

    e = (r[breach] - es[breach]) / sig[breach]
    mean_e = float(np.mean(e))
    if n_exc < 2:
        return {
            "n_exceedances": n_exc,
            "mean_std_exceedance": round_opt(mean_e, 4),
            "t_stat": None,
            "pvalue_two_sided": None,
            "pvalue_underest": None,
        }

    sd_e = float(np.std(e, ddof=1))
    if sd_e <= 1e-12:
        t_stat = 0.0 if abs(mean_e) <= 1e-12 else math.copysign(1e6, mean_e)
    else:
        t_stat = mean_e / (sd_e / math.sqrt(n_exc))

    df = n_exc - 1
    p_two = float(2.0 * _student_t.sf(abs(t_stat), df=df))
    p_under = float(_student_t.cdf(t_stat, df=df))
    return {
        "n_exceedances": n_exc,
        "mean_std_exceedance": round_opt(mean_e, 4),
        "t_stat": round_opt(t_stat, 4),
        "pvalue_two_sided": round_opt(p_two, 4),
        "pvalue_underest": round_opt(p_under, 4),
    }


def backtest_fhs_oos(
    simple_rets: np.ndarray,
    alpha: float = 0.05,
    min_window: int = 120,
    refit_every: int = 20,
) -> dict[str, Any]:
    """Strictly expanding out-of-sample (no-lookahead) FHS backtest returning Christoffersen and McNeil-Frey tests."""
    rets = np.asarray(simple_rets, dtype=np.float64).ravel()
    rets = rets[np.isfinite(rets)]
    n = len(rets)
    if n <= min_window + 5:
        return {"n_oos": 0, "christoffersen": {}, "mcneil_frey": {}}

    rets_pct = rets * 100.0
    realized: list[float] = []
    var_list: list[float] = []
    es_list: list[float] = []
    sig_list: list[float] = []
    hits: list[int] = []

    fit: dict[str, Any] | None = None
    sigma2_t = 0.0
    z_pool = np.array([], dtype=np.float64)

    for t in range(min_window, n):
        if fit is None or ((t - min_window) % max(1, refit_every) == 0):
            fit = _fit_vol_filter_cascade(rets_pct[:t])
            if fit is None:
                continue
            sigma2_t = float(fit["sigma_1d"]) ** 2
            z_raw = np.asarray(fit["std_resid"], dtype=np.float64)
            z_pool = z_raw[np.isfinite(z_raw)]
        else:
            # Causal 1-step variance recursion using realized return at t-1
            mu_prev = float(fit["mu_1d"])
            eps_prev = float(rets_pct[t - 1]) - mu_prev
            sigma_prev = math.sqrt(max(sigma2_t, 1e-12))
            z_new = eps_prev / sigma_prev
            if math.isfinite(z_new):
                z_pool = np.append(z_pool, z_new)
            if fit["model_type"] == "ewma_vt_fallback":
                sigma2_t = 0.94 * sigma2_t + 0.06 * (eps_prev * eps_prev)
            else:
                sigma2_t = (
                    float(fit["omega"])
                    + (float(fit["alpha1"]) + float(fit["gamma1"]) * (1.0 if eps_prev < 0.0 else 0.0))
                    * (eps_prev * eps_prev)
                    + float(fit["beta1"]) * sigma2_t
                )

        if len(z_pool) < 30 or sigma2_t <= 1e-12:
            continue

        mu_t = float(fit["mu_1d"])
        sigma_t = math.sqrt(max(sigma2_t, 1e-12))
        fhs_rets = mu_t + sigma_t * z_pool
        var_t = float(np.percentile(fhs_rets, alpha * 100.0))
        tail = fhs_rets[fhs_rets <= var_t]
        es_t = float(np.mean(tail)) if len(tail) > 0 else var_t

        r_t = float(rets_pct[t])
        realized.append(r_t)
        var_list.append(var_t)
        es_list.append(es_t)
        sig_list.append(sigma_t)
        hits.append(1 if r_t < var_t else 0)

    if len(hits) == 0:
        return {"n_oos": 0, "christoffersen": {}, "mcneil_frey": {}}

    return {
        "n_oos": len(hits),
        "alpha": alpha,
        "christoffersen": christoffersen_backtest(np.asarray(hits, dtype=np.int64), alpha=alpha),
        "mcneil_frey": mcneil_frey_es_test(
            np.asarray(realized, dtype=np.float64),
            np.asarray(var_list, dtype=np.float64),
            np.asarray(es_list, dtype=np.float64),
            np.asarray(sig_list, dtype=np.float64),
        ),
    }


def fit_garch(simple_rets: np.ndarray) -> tuple[float | None, float | None, float | None]:
    """Fit a Student-t GJR-GARCH / GARCH model with convergence & stationarity guards (3-tuple API)."""
    res = fit_garch_fhs(simple_rets)
    if not res:
        return None, None, None
    return res.get("garch_vol"), res.get("garch_5d"), res.get("garch_nu")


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
