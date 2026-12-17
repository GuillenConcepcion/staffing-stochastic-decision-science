"""Chapters 5 & 7: Deterministic vs. M/M/c (Erlang-C) Queueing & Hourly P&L Model."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import DEFAULT_ECONOMICS, StaffingEconomics


def erlang_c_metrics(arrival_rate_hr: float, service_rate_hr: float, cashiers: int) -> dict[str, float]:
    """Exact M/M/c (Erlang-C) steady-state queueing metrics.

    When traffic intensity rho = lambda / (c * mu) >= 1, the queue is unstable;
    we return a finite saturation proxy (capped at 45 minutes wait) to represent
    physical store capacity limits and heavy customer balking.
    """
    if cashiers < 1:
        raise ValueError("cashiers must be >= 1")
    lam = max(float(arrival_rate_hr), 1e-6)
    mu = float(service_rate_hr)
    a = lam / mu  # offered load in Erlangs
    rho = a / cashiers

    if rho >= 0.995:
        # Saturated regime: smooth high-wait penalty proportional to overload
        overload = max(rho - 0.995, 0.0)
        wq_min = min(45.0, 18.0 + 40.0 * overload)
        return {
            "utilization": float(rho),
            "prob_wait": 1.0,
            "wq_min": float(wq_min),
            "lq_customers": float(lam * (wq_min / 60.0)),
            "is_stable": 0.0,
        }

    # Numerically stable log-domain / iterative Erlang-C calculation
    terms = [1.0]
    for k in range(1, cashiers):
        terms.append(terms[-1] * (a / k))
    last_term = terms[-1] * (a / cashiers) / (1.0 - rho)
    p0 = 1.0 / (sum(terms) + last_term)
    prob_wait = last_term * p0
    wq_hours = prob_wait / (cashiers * mu - lam)
    wq_min = min(45.0, wq_hours * 60.0)
    lq = lam * (wq_min / 60.0)

    return {
        "utilization": float(rho),
        "prob_wait": float(prob_wait),
        "wq_min": float(wq_min),
        "lq_customers": float(lq),
        "is_stable": 1.0,
    }


def evaluate_hourly_economics(
    arrival_rate_hr: float,
    cashiers: int,
    econ: StaffingEconomics = DEFAULT_ECONOMICS,
    model_type: str = "erlang_c",
) -> dict[str, float]:
    """Map staffing level c and arrival rate lambda to hourly net profit (USD).

    Supports:
    - `deterministic`: zero waiting if c * mu >= lambda, else excess demand lost immediately.
    - `erlang_c`: M/M/c waiting time Wq drives smooth customer abandonment and future churn.
    """
    lam = max(float(arrival_rate_hr), 0.0)
    mu = econ.service_rate_per_cashier_hr
    wage_cost = cashiers * econ.hourly_wage_usd

    if model_type == "deterministic":
        served = min(lam, cashiers * mu)
        lost = max(0.0, lam - served)
        wq_min = 0.0 if lost == 0.0 else min(30.0, (lost / max(cashiers * mu, 1e-6)) * 60.0)
        gross_margin = served * econ.avg_basket_gross_margin_usd
        churn_penalty = 0.0
        net_profit = gross_margin - wage_cost
        return {
            "cashiers": float(cashiers),
            "arrival_rate_hr": lam,
            "utilization": lam / (cashiers * mu),
            "wq_min": wq_min,
            "abandonment_rate": lost / max(lam, 1e-9),
            "served_customers": served,
            "wage_cost_usd": wage_cost,
            "gross_margin_usd": gross_margin,
            "churn_penalty_usd": churn_penalty,
            "net_profit_usd": net_profit,
        }

    q = erlang_c_metrics(lam, mu, cashiers)
    wq = q["wq_min"]
    # Exponential abandonment curve: 50% abandon at wait_abandonment_half_life_min
    decay = math.log(2.0) / econ.wait_abandonment_half_life_min
    abandon_rate = 1.0 - math.exp(-decay * wq)
    served = lam * (1.0 - abandon_rate)
    gross_margin = served * econ.avg_basket_gross_margin_usd

    # Delayed churn penalty among served customers who experienced long queues
    churn_prob = min(econ.max_churn_penalty_prob, econ.churn_sensitivity_per_min * wq)
    churn_penalty = served * churn_prob * econ.future_clv_at_risk_usd
    net_profit = gross_margin - wage_cost - churn_penalty

    return {
        "cashiers": float(cashiers),
        "arrival_rate_hr": lam,
        "utilization": q["utilization"],
        "wq_min": wq,
        "abandonment_rate": abandon_rate,
        "served_customers": served,
        "wage_cost_usd": wage_cost,
        "gross_margin_usd": gross_margin,
        "churn_penalty_usd": churn_penalty,
        "net_profit_usd": net_profit,
    }


def sweep_staffing_curve(
    arrival_rate_hr: float,
    min_cashiers: int = 2,
    max_cashiers: int = 12,
    econ: StaffingEconomics = DEFAULT_ECONOMICS,
) -> pd.DataFrame:
    """Compare Deterministic vs. Erlang-C across staffing levels for a single store."""
    rows = []
    for c in range(min_cashiers, max_cashiers + 1):
        det = evaluate_hourly_economics(arrival_rate_hr, c, econ=econ, model_type="deterministic")
        erl = evaluate_hourly_economics(arrival_rate_hr, c, econ=econ, model_type="erlang_c")
        rows.append(
            {
                "cashiers": c,
                "det_net_profit_usd": det["net_profit_usd"],
                "det_wq_min": det["wq_min"],
                "erlang_net_profit_usd": erl["net_profit_usd"],
                "erlang_wq_min": erl["wq_min"],
                "erlang_abandon_pct": erl["abandonment_rate"] * 100.0,
                "erlang_churn_penalty_usd": erl["churn_penalty_usd"],
                "wage_cost_usd": erl["wage_cost_usd"],
            }
        )
    return pd.DataFrame(rows)


def demonstrate_jensen_inequality(
    mean_arrival_rate: float,
    demand_cv: float,
    cashiers: int,
    n_draws: int = 2000,
    econ: StaffingEconomics = DEFAULT_ECONOMICS,
    seed: int = 42,
) -> dict[str, float]:
    """Empirically demonstrate Vaughan Ch. 7 warning: E[g(lambda)] != g(E[lambda]).

    Plugging the mean arrival rate into Erlang-C severely underestimates expected
    waiting time and overestimates expected profit because Wq(lambda) is strongly convex.
    """
    rng = np.random.default_rng(seed)
    shape_k = 1.0 / max(demand_cv**2, 1e-4)
    scale_theta = mean_arrival_rate / shape_k
    draws = rng.gamma(shape=shape_k, scale=scale_theta, size=n_draws)

    plug_in = evaluate_hourly_economics(mean_arrival_rate, cashiers, econ=econ, model_type="erlang_c")
    mc_evals = [evaluate_hourly_economics(float(d), cashiers, econ=econ, model_type="erlang_c") for d in draws]
    mc_wq = float(np.mean([e["wq_min"] for e in mc_evals]))
    mc_profit = float(np.mean([e["net_profit_usd"] for e in mc_evals]))

    return {
        "cashiers": float(cashiers),
        "mean_lambda": mean_arrival_rate,
        "demand_cv": demand_cv,
        "plugin_wq_min": plug_in["wq_min"],
        "expected_wq_min": mc_wq,
        "jensen_wait_gap_min": mc_wq - plug_in["wq_min"],
        "plugin_profit_usd": plug_in["net_profit_usd"],
        "expected_profit_usd": mc_profit,
        "jensen_profit_bias_usd": plug_in["net_profit_usd"] - mc_profit,
    }
