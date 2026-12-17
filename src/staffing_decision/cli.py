"""Idempotent CLI pipeline for Stochastic Store Staffing Decision Science."""

from __future__ import annotations

import argparse
import json

from .config import DATA_PROCESSED_DIR, DEFAULT_ECONOMICS, REGIONAL_NETWORK, REPORTS_FIGURES_DIR
from .dashboard import build_standalone_dashboard
from .fermi import build_network_fermi_table
from .optimization import compare_network_policies, evaluate_network_saa
from .simulation import (
    run_hypothesis_suite,
    run_monthly_simulation,
    validate_traffic_contract,
    write_run_manifest,
)
from .uncertainty import generate_historical_traffic
from .visualization import (
    plot_bayesian_uncertainty_and_cvar,
    plot_deterministic_vs_erlangc_jensen,
    plot_headcount_frontier,
    plot_multistore_milp_redistribution,
)


def run_pipeline(n_draws: int = 600, n_hours: int = 120) -> dict:
    """Execute full reproducible pipeline: Fermi -> Traffic -> SAA -> MILP -> Plots -> Dashboard."""
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fermi_df = build_network_fermi_table(REGIONAL_NETWORK, econ=DEFAULT_ECONOMICS)
    traffic_df = generate_historical_traffic(REGIONAL_NETWORK, n_hours_per_store=n_hours)
    validate_traffic_contract(traffic_df)
    saa_df = evaluate_network_saa(traffic_df, REGIONAL_NETWORK, n_draws=n_draws, econ=DEFAULT_ECONOMICS)
    policies_df, alloc_map = compare_network_policies(saa_df, stores=REGIONAL_NETWORK)
    monthly_df, hourly_profits = run_monthly_simulation(
        alloc_map, stores=REGIONAL_NETWORK, econ=DEFAULT_ECONOMICS
    )
    hypotheses = run_hypothesis_suite(
        traffic_df, hourly_profits, stores=REGIONAL_NETWORK, econ=DEFAULT_ECONOMICS
    )

    fermi_df.to_csv(DATA_PROCESSED_DIR / "fermi_business_case.csv", index=False)
    traffic_df.to_csv(DATA_PROCESSED_DIR / "historical_traffic.csv", index=False)
    saa_df.to_csv(DATA_PROCESSED_DIR / "network_saa_grid.csv", index=False)
    policies_df.to_csv(DATA_PROCESSED_DIR / "policy_comparison.csv", index=False)
    monthly_df.to_csv(DATA_PROCESSED_DIR / "monthly_simulation.csv", index=False)
    (DATA_PROCESSED_DIR / "hypothesis_tests.json").write_text(
        json.dumps(hypotheses, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    alloc_map["4. MILP Exacto (Misma Plantilla, Averso al Riesgo)"].to_csv(
        DATA_PROCESSED_DIR / "alloc_milp_fixed.csv", index=False
    )
    alloc_map["5. MILP Óptimo Regional (Averso al Riesgo + SLA)"].to_csv(
        DATA_PROCESSED_DIR / "alloc_milp_optimal.csv", index=False
    )

    manifest_path = write_run_manifest(
        DATA_PROCESSED_DIR, econ=DEFAULT_ECONOMICS, n_draws=n_draws, n_hours=n_hours
    )

    plot_deterministic_vs_erlangc_jensen(REPORTS_FIGURES_DIR, econ=DEFAULT_ECONOMICS)
    plot_bayesian_uncertainty_and_cvar(traffic_df, REPORTS_FIGURES_DIR, econ=DEFAULT_ECONOMICS)
    plot_multistore_milp_redistribution(policies_df, alloc_map, REPORTS_FIGURES_DIR)
    plot_headcount_frontier(saa_df, REPORTS_FIGURES_DIR)

    dash_path = build_standalone_dashboard(processed_dir=DATA_PROCESSED_DIR)

    return {
        "policies": policies_df.to_dict(orient="records"),
        "monthly_simulation": monthly_df.to_dict(orient="records"),
        "manifest": str(manifest_path),
        "dashboard": str(dash_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stochastic Store Staffing Pipeline CLI")
    parser.add_argument("--draws", type=int, default=600, help="Monte Carlo draws per (store, c)")
    parser.add_argument("--hours", type=int, default=120, help="Historical hours simulated per store")
    args = parser.parse_args()
    result = run_pipeline(n_draws=args.draws, n_hours=args.hours)
    print(json.dumps(result["policies"], indent=2))


if __name__ == "__main__":
    main()
