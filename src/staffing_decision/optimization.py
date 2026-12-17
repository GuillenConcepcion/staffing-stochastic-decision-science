"""Chapter 7: Stochastic Monte Carlo (SAA) Optimization & Exact Multi-Store MILP Allocation."""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from .config import (
    DEFAULT_ECONOMICS,
    RANDOM_STATE,
    REGIONAL_NETWORK,
    StaffingEconomics,
    StoreProfile,
)
from .queueing import evaluate_hourly_economics
from .uncertainty import fit_bayesian_gamma_poisson, summarize_uncertainty_metrics


def evaluate_store_monte_carlo_saa(
    store: StoreProfile,
    observed_arrivals: np.ndarray | None = None,
    n_draws: int = 800,
    econ: StaffingEconomics = DEFAULT_ECONOMICS,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Sample Average Approximation (Monte Carlo) across all feasible staffing levels for one store.

    Implements Vaughan Ch. 7 (Example 7-5 generalized):
    Draws N stochastic realizations of hourly arrival rate lambda_i from the Bayesian
    Gamma predictive distribution, evaluates Erlang-C P&L for every (c, lambda_i),
    and aggregates Expected Profit, CARA Certainty Equivalent, CVaR-95%, and SLA compliance.
    """
    rng = np.random.default_rng(seed + zlib.crc32(store.store_id.encode("utf-8")) % 10000)

    if observed_arrivals is not None and len(observed_arrivals) > 0:
        bayes = fit_bayesian_gamma_poisson(observed_arrivals)
        lam_mean = bayes["posterior_mean_lambda"]
        cv = bayes["predictive_cv"]
    else:
        lam_mean = store.mean_arrival_rate_hr
        cv = store.demand_cv

    shape_k = 1.0 / max(cv**2, 1e-4)
    scale_theta = lam_mean / shape_k
    lam_draws = rng.gamma(shape=shape_k, scale=scale_theta, size=n_draws)

    rows = []
    for c in range(store.min_cashiers, store.max_cashiers + 1):
        det = evaluate_hourly_economics(lam_mean, c, econ=econ, model_type="deterministic")
        plugin = evaluate_hourly_economics(lam_mean, c, econ=econ, model_type="erlang_c")

        profits = np.empty(n_draws, dtype=float)
        waits = np.empty(n_draws, dtype=float)
        abandons = np.empty(n_draws, dtype=float)
        for i, lam_i in enumerate(lam_draws):
            ev = evaluate_hourly_economics(float(lam_i), c, econ=econ, model_type="erlang_c")
            profits[i] = ev["net_profit_usd"]
            waits[i] = ev["wq_min"]
            abandons[i] = ev["abandonment_rate"]

        summary = summarize_uncertainty_metrics(profits, waits, econ=econ)
        rows.append(
            {
                "store_id": store.store_id,
                "store_name": store.store_name,
                "segment": store.segment,
                "cashiers": c,
                "wage_cost_usd": c * econ.hourly_wage_usd,
                "det_profit_usd": det["net_profit_usd"],
                "plugin_erlang_profit_usd": plugin["net_profit_usd"],
                "plugin_wait_min": plugin["wq_min"],
                "expected_profit_usd": summary["expected_profit_usd"],
                "profit_std_usd": summary["profit_std_usd"],
                "cvar_95_profit_usd": summary["cvar_95_profit_usd"],
                "certainty_equivalent_usd": summary["certainty_equivalent_usd"],
                "expected_wait_min": summary["expected_wait_min"],
                "p95_wait_min": summary["p95_wait_min"],
                "sla_breach_prob": summary["sla_breach_prob"],
                "expected_abandon_pct": float(np.mean(abandons) * 100.0),
                "is_current_staffing": int(c == store.current_cashiers),
            }
        )
    return pd.DataFrame(rows)


def evaluate_network_saa(
    traffic_df: pd.DataFrame,
    stores: tuple[StoreProfile, ...] = REGIONAL_NETWORK,
    n_draws: int = 600,
    econ: StaffingEconomics = DEFAULT_ECONOMICS,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Run Monte Carlo SAA evaluation for every (store, cashier_count) pair in the network."""
    frames = []
    for store in stores:
        obs = traffic_df.loc[traffic_df["store_id"] == store.store_id, "observed_arrivals"].to_numpy()
        frames.append(
            evaluate_store_monte_carlo_saa(
                store, observed_arrivals=obs, n_draws=n_draws, econ=econ, seed=seed
            )
        )
    return pd.concat(frames, ignore_index=True)


def solve_network_milp(
    network_saa_df: pd.DataFrame,
    total_headcount_limit: int,
    objective_col: str = "certainty_equivalent_usd",
    max_sla_breach_prob: float | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Exact Mixed-Integer Linear Program (MILP) choosing optimal cashiers per store.

    Decision variables: binary x_{s, c} in {0, 1} = 1 if store s receives c cashiers.
    Constraints:
    1. Exactly one staffing level per store: sum_c x_{s, c} == 1.
    2. Regional headcount / payroll cap: sum_{s, c} c * x_{s, c} <= total_headcount_limit.
    3. Optional per-store SLA guardrail (falls back to lowest breach option if infeasible).
    """
    df = network_saa_df.copy().reset_index(drop=True)
    stores = list(df["store_id"].unique())
    n_vars = len(df)

    # Objective: maximize selected objective_col -> minimize negative
    c_obj = -df[objective_col].to_numpy(dtype=float)

    # Optional soft/hard SLA penalty if requested
    if max_sla_breach_prob is not None:
        breach_excess = np.maximum(0.0, df["sla_breach_prob"].to_numpy(dtype=float) - max_sla_breach_prob)
        c_obj = c_obj + 5000.0 * breach_excess

    # Constraint matrix: one row per store (equality == 1) + one row for total headcount (<= limit)
    n_stores = len(stores)
    A = np.zeros((n_stores + 1, n_vars), dtype=float)
    lb = np.zeros(n_stores + 1, dtype=float)
    ub = np.zeros(n_stores + 1, dtype=float)

    for s_idx, sid in enumerate(stores):
        mask = (df["store_id"] == sid).to_numpy()
        A[s_idx, mask] = 1.0
        lb[s_idx] = 1.0
        ub[s_idx] = 1.0

    A[n_stores, :] = df["cashiers"].to_numpy(dtype=float)
    lb[n_stores] = 0.0
    ub[n_stores] = float(total_headcount_limit)

    res = milp(
        c=c_obj,
        integrality=np.ones(n_vars, dtype=int),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(A, lb, ub),
    )
    if not res.success:
        raise RuntimeError(f"MILP failed to converge: {res.message}")

    chosen_mask = np.round(res.x).astype(bool)
    alloc = df.loc[chosen_mask].copy().reset_index(drop=True)

    summary = {
        "total_cashiers": float(alloc["cashiers"].sum()),
        "total_hourly_wage_usd": float(alloc["wage_cost_usd"].sum()),
        "total_expected_profit_usd": float(alloc["expected_profit_usd"].sum()),
        "total_certainty_equivalent_usd": float(alloc["certainty_equivalent_usd"].sum()),
        "total_cvar_95_usd": float(alloc["cvar_95_profit_usd"].sum()),
        "avg_expected_wait_min": float(alloc["expected_wait_min"].mean()),
        "max_expected_wait_min": float(alloc["expected_wait_min"].max()),
        "avg_sla_breach_prob": float(alloc["sla_breach_prob"].mean()),
    }
    return alloc, summary


def solve_vaughan_redistribution_heuristic(
    network_saa_df: pd.DataFrame,
    stores: tuple[StoreProfile, ...] = REGIONAL_NETWORK,
    max_steps: int = 30,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Vaughan Ch. 7 heuristic: iteratively move 1 cashier from lowest-wait to highest-wait store.

    Reproduces the regional equalization heuristic described in Chapter 7 (p. 183)
    while keeping total regional headcount fixed, as a benchmark against exact MILP.
    """
    current = {s.store_id: s.current_cashiers for s in stores}
    bounds = {s.store_id: (s.min_cashiers, s.max_cashiers) for s in stores}
    lookup = network_saa_df.set_index(["store_id", "cashiers"])

    def _gap(alloc_map: dict[str, int]) -> float:
        waits = [float(lookup.loc[(sid, c), "expected_wait_min"]) for sid, c in alloc_map.items()]
        return max(waits) - min(waits)

    for _ in range(max_steps):
        waits = {sid: float(lookup.loc[(sid, c), "expected_wait_min"]) for sid, c in current.items()}
        donors = [sid for sid, c in current.items() if c > bounds[sid][0]]
        receivers = [sid for sid, c in current.items() if c < bounds[sid][1]]
        if not donors or not receivers:
            break
        best_donor = min(donors, key=lambda sid: waits[sid])
        worst_recv = max(receivers, key=lambda sid: waits[sid])
        if best_donor == worst_recv:
            break
        candidate = dict(current)
        candidate[best_donor] -= 1
        candidate[worst_recv] += 1
        if _gap(candidate) < _gap(current) - 1e-4:
            current = candidate
        else:
            break

    rows = [
        network_saa_df.loc[
            (network_saa_df["store_id"] == sid) & (network_saa_df["cashiers"] == c)
        ].iloc[0]
        for sid, c in current.items()
    ]
    alloc = pd.DataFrame(rows).reset_index(drop=True)
    summary = {
        "total_cashiers": float(alloc["cashiers"].sum()),
        "total_hourly_wage_usd": float(alloc["wage_cost_usd"].sum()),
        "total_expected_profit_usd": float(alloc["expected_profit_usd"].sum()),
        "total_certainty_equivalent_usd": float(alloc["certainty_equivalent_usd"].sum()),
        "total_cvar_95_usd": float(alloc["cvar_95_profit_usd"].sum()),
        "avg_expected_wait_min": float(alloc["expected_wait_min"].mean()),
        "max_expected_wait_min": float(alloc["expected_wait_min"].max()),
        "avg_sla_breach_prob": float(alloc["sla_breach_prob"].mean()),
    }
    return alloc, summary


def compare_network_policies(
    network_saa_df: pd.DataFrame,
    stores: tuple[StoreProfile, ...] = REGIONAL_NETWORK,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Compare 5 regional staffing policies on the exact same stochastic evaluation grid."""
    total_current_headcount = sum(s.current_cashiers for s in stores)

    # 1. Status Quo
    sq_alloc = network_saa_df.loc[network_saa_df["is_current_staffing"] == 1].reset_index(drop=True)

    # 2. Deterministic Naive (each store picks deterministic optimum)
    det_idx = network_saa_df.groupby("store_id")["det_profit_usd"].idxmax()
    det_alloc = network_saa_df.loc[det_idx].reset_index(drop=True)

    # 3. Vaughan Wait-Equalization Heuristic (same headcount as Status Quo)
    vaughan_alloc, _ = solve_vaughan_redistribution_heuristic(network_saa_df, stores=stores)

    # 4. Exact MILP Fixed Headcount (Risk-Averse Certainty Equivalent, zero extra payroll!)
    milp_fixed_alloc, _ = solve_network_milp(
        network_saa_df,
        total_headcount_limit=total_current_headcount,
        objective_col="certainty_equivalent_usd",
    )

    # 5. Exact MILP Optimal Growth (Unconstrained headcount, Risk-Averse CE + SLA guardrail)
    total_max_headcount = sum(s.max_cashiers for s in stores)
    milp_opt_alloc, _ = solve_network_milp(
        network_saa_df,
        total_headcount_limit=total_max_headcount,
        objective_col="certainty_equivalent_usd",
        max_sla_breach_prob=0.05,
    )

    policies = [
        ("1. Status Quo (Actual)", sq_alloc),
        ("2. Determinista Ingenuo (Sin Colas)", det_alloc),
        ("3. Heurística Vaughan (Reasignación = Plantilla)", vaughan_alloc),
        ("4. MILP Exacto (Misma Plantilla, Averso al Riesgo)", milp_fixed_alloc),
        ("5. MILP Óptimo Regional (Averso al Riesgo + SLA)", milp_opt_alloc),
    ]

    summary_rows = []
    alloc_map: dict[str, pd.DataFrame] = {}
    sq_profit = float(sq_alloc["expected_profit_usd"].sum())
    for name, alloc in policies:
        alloc_map[name] = alloc
        exp_p = float(alloc["expected_profit_usd"].sum())
        summary_rows.append(
            {
                "policy": name,
                "total_cashiers": int(alloc["cashiers"].sum()),
                "hourly_wage_usd": round(float(alloc["wage_cost_usd"].sum()), 2),
                "expected_profit_hr_usd": round(exp_p, 2),
                "incremental_profit_hr_usd": round(exp_p - sq_profit, 2),
                "certainty_equivalent_hr_usd": round(float(alloc["certainty_equivalent_usd"].sum()), 2),
                "cvar_95_hr_usd": round(float(alloc["cvar_95_profit_usd"].sum()), 2),
                "avg_wait_min": round(float(alloc["expected_wait_min"].mean()), 2),
                "max_store_wait_min": round(float(alloc["expected_wait_min"].max()), 2),
                "avg_sla_breach_pct": round(float(alloc["sla_breach_prob"].mean() * 100.0), 1),
            }
        )
    return pd.DataFrame(summary_rows), alloc_map
