"""Domain configuration, unit economics, and multi-store network definitions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
REPORTS_DASHBOARD_DIR = PROJECT_ROOT / "reports" / "dashboard"

RANDOM_STATE = 42


@dataclass(frozen=True)
class StaffingEconomics:
    """Explicit unit-economics & behavioral parameters linking queues to P&L.

    Grounded in Vaughan Chapters 5-7:
    - Overstaffing incurs direct hourly wages without marginal productivity.
    - Understaffing increases waiting time Wq, triggering immediate balking/abandonment
      (foregone sales) and delayed customer churn (foregone CLV).
    """

    hourly_wage_usd: float = 22.0
    service_rate_per_cashier_hr: float = 14.0  # mu: customers served per cashier per hour
    avg_basket_gross_margin_usd: float = 16.5  # immediate gross margin per completed sale
    future_clv_at_risk_usd: float = 140.0  # future CLV lost if wait triggers churn
    wait_abandonment_half_life_min: float = 8.0  # wait time where 50% abandon queue
    churn_sensitivity_per_min: float = 0.012  # incremental churn probability per minute waited
    max_churn_penalty_prob: float = 0.25  # cap on wait-induced churn probability
    sla_target_wait_min: float = 4.0  # executive SLA guardrail for average wait
    risk_aversion_gamma: float = 0.0025  # CARA risk-aversion coefficient (concave utility)


@dataclass(frozen=True)
class StoreProfile:
    """Operational profile for a retail store in the regional network."""

    store_id: str
    store_name: str
    segment: str
    mean_arrival_rate_hr: float  # true underlying lambda (customers/hour)
    demand_cv: float  # coefficient of variation capturing demand volatility
    current_cashiers: int  # status-quo staffing level
    max_cashiers: int = 12
    min_cashiers: int = 2


DEFAULT_ECONOMICS = StaffingEconomics()

REGIONAL_NETWORK: tuple[StoreProfile, ...] = (
    StoreProfile("ST-01", "Downtown Flagship", "Urban Peak", 68.0, 0.28, current_cashiers=5),
    StoreProfile("ST-02", "Tech District Hub", "Urban Peak", 58.0, 0.24, current_cashiers=5),
    StoreProfile("ST-03", "Airport Express", "High Volatility", 52.0, 0.36, current_cashiers=4),
    StoreProfile("ST-04", "Central Mall", "Suburban", 46.0, 0.22, current_cashiers=5),
    StoreProfile("ST-05", "Northside Plaza", "Suburban", 38.0, 0.18, current_cashiers=5),
    StoreProfile("ST-06", "Harbor Promenade", "Tourist Volatile", 44.0, 0.34, current_cashiers=4),
    StoreProfile("ST-07", "Westgate Retail", "Neighborhood", 29.0, 0.16, current_cashiers=4),
    StoreProfile("ST-08", "Eastbrook Corner", "Neighborhood", 24.0, 0.15, current_cashiers=4),
)
