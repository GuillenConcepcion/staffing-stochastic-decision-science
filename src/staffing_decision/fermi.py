"""Chapter 5: Simplification, Fermi Business Cases, and Taylor First/Second-Order Analysis."""

from __future__ import annotations

import math

import pandas as pd

from .config import DEFAULT_ECONOMICS, REGIONAL_NETWORK, StaffingEconomics, StoreProfile


def fermi_store_business_case(
    store: StoreProfile,
    econ: StaffingEconomics = DEFAULT_ECONOMICS,
    operating_hours_per_day: float = 10.0,
    days_per_month: int = 30,
) -> dict[str, float | int | str]:
    """Back-of-the-envelope Fermi sizing before building stochastic or ML models.

    Demonstrates Vaughan Ch. 5:
    - Estimate deterministic minimum cashiers ceil(lambda / mu).
    - Estimate hourly revenue-at-risk vs. wage cost to bound the business case.
    """
    lam = store.mean_arrival_rate_hr
    mu = econ.service_rate_per_cashier_hr
    det_min_cashiers = max(store.min_cashiers, math.ceil(lam / mu))
    utilization_at_current = lam / (store.current_cashiers * mu)
    hourly_gross_potential = lam * econ.avg_basket_gross_margin_usd
    hourly_wage_current = store.current_cashiers * econ.hourly_wage_usd
    wage_to_margin_ratio = hourly_wage_current / max(hourly_gross_potential, 1e-9)

    # First-order Fermi rule: adding 1 cashier pays for itself if it saves >= wage / margin sales
    breakeven_saved_customers_hr = econ.hourly_wage_usd / econ.avg_basket_gross_margin_usd
    breakeven_pct_traffic = (breakeven_saved_customers_hr / max(lam, 1e-9)) * 100.0
    monthly_potential_usd = hourly_gross_potential * operating_hours_per_day * days_per_month

    return {
        "store_id": store.store_id,
        "store_name": store.store_name,
        "segment": store.segment,
        "lambda_hr": lam,
        "current_cashiers": store.current_cashiers,
        "fermi_min_cashiers": det_min_cashiers,
        "current_utilization": round(utilization_at_current, 3),
        "hourly_gross_potential_usd": round(hourly_gross_potential, 2),
        "hourly_wage_current_usd": round(hourly_wage_current, 2),
        "wage_to_margin_pct": round(wage_to_margin_ratio * 100.0, 2),
        "breakeven_saved_customers_hr": round(breakeven_saved_customers_hr, 2),
        "breakeven_traffic_pct": round(breakeven_pct_traffic, 2),
        "monthly_gross_potential_usd": round(monthly_potential_usd, 2),
    }


def build_network_fermi_table(
    stores: tuple[StoreProfile, ...] = REGIONAL_NETWORK,
    econ: StaffingEconomics = DEFAULT_ECONOMICS,
) -> pd.DataFrame:
    """Compute preliminary Fermi business cases for the full store network."""
    return pd.DataFrame([fermi_store_business_case(s, econ=econ) for s in stores])
