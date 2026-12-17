"""Comprehensive test suite for Stochastic Store Staffing Decision Science (Vaughan Ch. 5-8)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from staffing_decision.api import create_app
from staffing_decision.config import DEFAULT_ECONOMICS, REGIONAL_NETWORK
from staffing_decision.dashboard import build_standalone_dashboard
from staffing_decision.fermi import build_network_fermi_table
from staffing_decision.optimization import (
    compare_network_policies,
    evaluate_network_saa,
    evaluate_store_monte_carlo_saa,
    solve_network_milp,
    solve_vaughan_redistribution_heuristic,
)
from staffing_decision.queueing import (
    demonstrate_jensen_inequality,
    erlang_c_metrics,
    evaluate_hourly_economics,
    sweep_staffing_curve,
)
from staffing_decision.simulation import (
    run_hypothesis_suite,
    run_monthly_simulation,
    validate_traffic_contract,
    write_run_manifest,
)
from staffing_decision.uncertainty import (
    cara_certainty_equivalent,
    compute_cvar,
    fit_bayesian_gamma_poisson,
    generate_historical_traffic,
)
from staffing_decision.visualization import plot_deterministic_vs_erlangc_jensen


def test_fermi_table_covers_all_stores() -> None:
    df = build_network_fermi_table(REGIONAL_NETWORK, econ=DEFAULT_ECONOMICS)
    assert len(df) == len(REGIONAL_NETWORK)
    assert (df["fermi_min_cashiers"] >= 2).all()
    assert (df["breakeven_saved_customers_hr"] > 0).all()


def test_erlang_c_monotonic_wait_reduction() -> None:
    q5 = erlang_c_metrics(arrival_rate_hr=60.0, service_rate_hr=14.0, cashiers=5)
    q7 = erlang_c_metrics(arrival_rate_hr=60.0, service_rate_hr=14.0, cashiers=7)
    assert q5["wq_min"] > q7["wq_min"]
    assert 0.0 <= q7["prob_wait"] <= 1.0

    ev_det = evaluate_hourly_economics(60.0, 5, model_type="deterministic")
    ev_erl = evaluate_hourly_economics(60.0, 5, model_type="erlang_c")
    assert ev_erl["wq_min"] > ev_det["wq_min"]


def test_jensen_inequality_holds_empirically() -> None:
    res = demonstrate_jensen_inequality(
        mean_arrival_rate=60.0, demand_cv=0.30, cashiers=6, n_draws=600, econ=DEFAULT_ECONOMICS
    )
    assert res["expected_wq_min"] > res["plugin_wq_min"]
    assert res["jensen_wait_gap_min"] > 0.0


def test_bayesian_posterior_and_risk_aversion() -> None:
    traffic = generate_historical_traffic(REGIONAL_NETWORK[:2], n_hours_per_store=80)
    obs = traffic.loc[traffic["store_id"] == "ST-01", "observed_arrivals"].to_numpy()
    bayes = fit_bayesian_gamma_poisson(obs)
    assert bayes["posterior_mean_lambda"] > 0.0
    assert bayes["predictive_cv"] > 0.0

    profits = np.array([100.0, 200.0, 300.0, -50.0, 250.0])
    ce_neutral = cara_certainty_equivalent(profits, gamma=0.0)
    ce_averse = cara_certainty_equivalent(profits, gamma=0.005)
    assert ce_averse < ce_neutral
    assert compute_cvar(profits, alpha=0.20) <= np.mean(profits)


def test_milp_beats_status_quo_and_respects_headcount() -> None:
    traffic = generate_historical_traffic(REGIONAL_NETWORK, n_hours_per_store=40)
    saa = evaluate_network_saa(traffic, REGIONAL_NETWORK, n_draws=120, econ=DEFAULT_ECONOMICS)
    policies, _ = compare_network_policies(saa, stores=REGIONAL_NETWORK)
    assert len(policies) == 5

    sq_cap = sum(s.current_cashiers for s in REGIONAL_NETWORK)
    alloc, summary = solve_network_milp(saa, total_headcount_limit=sq_cap)
    assert len(alloc) == len(REGIONAL_NETWORK)
    assert summary["total_cashiers"] <= sq_cap
    sq_profit = float(policies.loc[0, "expected_profit_hr_usd"])
    milp_fixed_profit = float(policies.loc[3, "expected_profit_hr_usd"])
    assert milp_fixed_profit >= sq_profit


def test_fastapi_and_dashboard(tmp_path: Path) -> None:
    client = TestClient(create_app())
    assert client.get("/health").status_code == 200
    resp = client.post(
        "/v1/optimize-store",
        json={"store_id": "TEST-1", "mean_arrival_rate_hr": 58.0, "demand_cv": 0.25, "n_draws": 150},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["recommended_cashiers"] >= 2
    assert body["expected_profit_hr_usd"] > 0.0

    out = build_standalone_dashboard(output_path=tmp_path / "dash.html", sync_github_pages=False)
    assert out.exists()
    assert "Stochastic Store Staffing" in out.read_text(encoding="utf-8")


def test_erlang_c_edge_cases() -> None:
    with pytest.raises(ValueError, match="cashiers must be >= 1"):
        erlang_c_metrics(arrival_rate_hr=40.0, service_rate_hr=14.0, cashiers=0)

    sat = erlang_c_metrics(arrival_rate_hr=100.0, service_rate_hr=14.0, cashiers=3)
    assert sat["is_stable"] == 0.0
    assert sat["prob_wait"] == 1.0
    assert 18.0 <= sat["wq_min"] <= 45.0


def test_saa_deterministic_and_vaughan_heuristic() -> None:
    store = REGIONAL_NETWORK[0]
    g1 = evaluate_store_monte_carlo_saa(store, n_draws=100, econ=DEFAULT_ECONOMICS, seed=42)
    g2 = evaluate_store_monte_carlo_saa(store, n_draws=100, econ=DEFAULT_ECONOMICS, seed=42)
    assert g1["expected_profit_usd"].equals(g2["expected_profit_usd"])

    traffic = generate_historical_traffic(REGIONAL_NETWORK, n_hours_per_store=40)
    saa = evaluate_network_saa(traffic, REGIONAL_NETWORK, n_draws=100, econ=DEFAULT_ECONOMICS)
    v_alloc, v_summary = solve_vaughan_redistribution_heuristic(saa, stores=REGIONAL_NETWORK)
    assert len(v_alloc) == len(REGIONAL_NETWORK)
    assert v_summary["total_cashiers"] == sum(s.current_cashiers for s in REGIONAL_NETWORK)

    _, sla_summary = solve_network_milp(
        saa,
        total_headcount_limit=sum(s.max_cashiers for s in REGIONAL_NETWORK),
        max_sla_breach_prob=0.05,
    )
    assert sla_summary["avg_sla_breach_prob"] <= 0.05


def test_fastapi_validation_and_dashboard_route() -> None:
    client = TestClient(create_app())
    bad_resp = client.post(
        "/v1/optimize-store",
        json={
            "store_id": "BAD-1",
            "mean_arrival_rate_hr": 50.0,
            "min_cashiers": 10,
            "max_cashiers": 5,
        },
    )
    assert bad_resp.status_code == 422

    dash_resp = client.get("/dashboard")
    assert dash_resp.status_code == 200
    assert "Stochastic Store Staffing" in dash_resp.text
    assert "X-Process-Time-Ms" in dash_resp.headers


def test_fastapi_optimize_network_endpoint() -> None:
    client = TestClient(create_app())
    payload = {
        "stores": [
            {"store_id": "N-1", "mean_arrival_rate_hr": 65.0, "demand_cv": 0.28, "n_draws": 120},
            {"store_id": "N-2", "mean_arrival_rate_hr": 28.0, "demand_cv": 0.16, "n_draws": 120},
        ],
        "total_headcount_limit": 12,
        "max_sla_breach_prob": 0.05,
    }
    resp = client.post("/v1/optimize-network", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_cashiers"] <= 12
    assert len(body["allocations"]) == 2
    assert body["total_expected_profit_hr_usd"] > 0.0

    # Infeasible headcount limit (< sum of min_cashiers=4) -> 422
    bad_payload = {**payload, "total_headcount_limit": 2}
    assert client.post("/v1/optimize-network", json=bad_payload).status_code == 422


def test_simulation_hypotheses_contract_and_manifest(tmp_path: Path) -> None:
    traffic = generate_historical_traffic(REGIONAL_NETWORK, n_hours_per_store=40)
    validate_traffic_contract(traffic)

    bad_df = traffic.drop(columns=["observed_arrivals"])
    with pytest.raises(ValueError, match="missing required columns"):
        validate_traffic_contract(bad_df)

    saa = evaluate_network_saa(traffic, REGIONAL_NETWORK, n_draws=100, econ=DEFAULT_ECONOMICS)
    _, alloc_map = compare_network_policies(saa, stores=REGIONAL_NETWORK)
    monthly_df, hourly = run_monthly_simulation(
        alloc_map, stores=REGIONAL_NETWORK, n_days=5, hours_per_day=10
    )
    assert len(monthly_df) == 4
    assert float(monthly_df.loc[3, "profit_mo"]) > float(monthly_df.loc[0, "profit_mo"])

    hyps = run_hypothesis_suite(traffic, hourly, stores=REGIONAL_NETWORK)
    assert len(hyps) == 4
    assert {h["id"] for h in hyps} == {"H1", "H2", "H3", "H4"}

    sample_csv = tmp_path / "monthly_simulation.csv"
    monthly_df.to_csv(sample_csv, index=False)
    manifest_path = write_run_manifest(tmp_path, n_draws=100, n_hours=40)
    assert manifest_path.exists()
    text = manifest_path.read_text(encoding="utf-8")
    assert "monthly_simulation.csv" in text
    assert "sha256" in text


def test_sweep_curve_and_figure_generation(tmp_path: Path) -> None:
    curve = sweep_staffing_curve(60.0, min_cashiers=4, max_cashiers=8)
    assert len(curve) == 5
    fig_path = plot_deterministic_vs_erlangc_jensen(output_dir=tmp_path)
    assert fig_path.exists()
    assert fig_path.stat().st_size > 10_000
