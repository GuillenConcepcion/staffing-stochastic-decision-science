"""Chapter 6: Frequentist & Bayesian Demand Uncertainty, Expected Utility, and Risk Aversion."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    DEFAULT_ECONOMICS,
    RANDOM_STATE,
    REGIONAL_NETWORK,
    StaffingEconomics,
    StoreProfile,
)


def generate_historical_traffic(
    stores: tuple[StoreProfile, ...] = REGIONAL_NETWORK,
    n_hours_per_store: int = 120,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Simulate realistic overdispersed hourly store arrival counts (Gamma-Poisson).

    Each hour draws a latent rate lambda_t ~ Gamma(k, theta) reflecting weather,
    weekday/weekend peaks, and social interactions (Vaughan Ch. 6), then observed
    arrivals N_t ~ Poisson(lambda_t).
    """
    rng = np.random.default_rng(seed)
    records = []
    for store in stores:
        shape_k = 1.0 / max(store.demand_cv**2, 1e-4)
        scale_theta = store.mean_arrival_rate_hr / shape_k
        latent_rates = rng.gamma(shape=shape_k, scale=scale_theta, size=n_hours_per_store)
        observed_arrivals = rng.poisson(lam=latent_rates)
        for hour_idx, (lat, obs) in enumerate(zip(latent_rates, observed_arrivals, strict=True)):
            records.append(
                {
                    "store_id": store.store_id,
                    "store_name": store.store_name,
                    "segment": store.segment,
                    "hour_idx": hour_idx,
                    "latent_rate_hr": round(float(lat), 3),
                    "observed_arrivals": int(obs),
                }
            )
    return pd.DataFrame(records)


def fit_bayesian_gamma_poisson(
    observed_arrivals: np.ndarray,
    prior_alpha: float = 2.0,
    prior_beta: float = 0.05,
) -> dict[str, float]:
    """Conjugate Gamma-Poisson Bayesian inference vs. Frequentist MLE.

    Prior: lambda ~ Gamma(alpha_0, rate=beta_0).
    Posterior: lambda | data ~ Gamma(alpha_0 + sum(y), rate=beta_0 + n).
    Also estimates overdispersion (empirical Gamma shape) for predictive Monte Carlo draws.
    """
    y = np.asarray(observed_arrivals, dtype=float)
    n = len(y)
    sample_mean = float(np.mean(y))
    sample_var = float(np.var(y, ddof=1)) if n > 1 else sample_mean
    post_alpha = prior_alpha + float(np.sum(y))
    post_beta = prior_beta + n
    post_mean = post_alpha / post_beta
    post_std = float(np.sqrt(post_alpha) / post_beta)

    # Empirical latent overdispersion variance: Var(Y) = E[lambda] + Var(lambda)
    latent_var = max(sample_var - sample_mean, 0.05 * sample_mean)
    pred_cv = float(np.sqrt(latent_var) / max(post_mean, 1e-6))

    return {
        "n_hours": float(n),
        "mle_mean_lambda": sample_mean,
        "sample_std": float(np.sqrt(sample_var)),
        "posterior_alpha": post_alpha,
        "posterior_beta": post_beta,
        "posterior_mean_lambda": post_mean,
        "posterior_std_lambda": post_std,
        "predictive_cv": pred_cv,
    }


def cara_certainty_equivalent(profits: np.ndarray, gamma: float) -> float:
    """Compute Certainty Equivalent (CE) under CARA concave utility u(x) = -exp(-gamma * x).

    Grounded in Vaughan Ch. 6 (Risk Aversion & St. Petersburg Paradox):
    - When gamma -> 0, CE equals E[profits] (risk-neutral).
    - When gamma > 0, CE penalizes downside variance: CE = -(1/gamma) * log(E[exp(-gamma * X)]).
    Uses log-sum-exp shift for numerical stability.
    """
    x = np.asarray(profits, dtype=float)
    if gamma <= 1e-12:
        return float(np.mean(x))
    z = -gamma * x
    z_max = float(np.max(z))
    log_mean_exp = z_max + float(np.log(np.mean(np.exp(z - z_max))))
    return float(-log_mean_exp / gamma)


def compute_cvar(profits: np.ndarray, alpha: float = 0.05) -> float:
    """Conditional Value-at-Risk (Expected Shortfall) of the worst `alpha` tail of hourly profit."""
    x = np.sort(np.asarray(profits, dtype=float))
    cutoff = max(1, int(np.floor(alpha * len(x))))
    return float(np.mean(x[:cutoff]))


def summarize_uncertainty_metrics(
    profits: np.ndarray,
    waits_min: np.ndarray,
    econ: StaffingEconomics = DEFAULT_ECONOMICS,
) -> dict[str, float]:
    """Summarize expected value, risk-adjusted Certainty Equivalent, CVaR-95%, and SLA breach."""
    p = np.asarray(profits, dtype=float)
    w = np.asarray(waits_min, dtype=float)
    return {
        "expected_profit_usd": float(np.mean(p)),
        "profit_std_usd": float(np.std(p, ddof=1)),
        "cvar_95_profit_usd": compute_cvar(p, alpha=0.05),
        "certainty_equivalent_usd": cara_certainty_equivalent(p, gamma=econ.risk_aversion_gamma),
        "expected_wait_min": float(np.mean(w)),
        "p95_wait_min": float(np.percentile(w, 95)),
        "sla_breach_prob": float(np.mean(w > econ.sla_target_wait_min)),
    }
