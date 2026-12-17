"""Editorial-quality Matplotlib/Seaborn figures for Chapters 5-8 analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import DEFAULT_ECONOMICS, REGIONAL_NETWORK, REPORTS_FIGURES_DIR, StaffingEconomics
from .optimization import solve_network_milp
from .queueing import demonstrate_jensen_inequality, evaluate_hourly_economics, sweep_staffing_curve
from .uncertainty import compute_cvar, fit_bayesian_gamma_poisson

plt.rcParams.update(
    {
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f8fafc",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    }
)


def plot_deterministic_vs_erlangc_jensen(
    output_dir: Path = REPORTS_FIGURES_DIR,
    econ: StaffingEconomics = DEFAULT_ECONOMICS,
) -> Path:
    """Figure 01: Deterministic vs. Erlang-C P&L + Empirical Jensen Inequality Gap."""
    output_dir.mkdir(parents=True, exist_ok=True)
    store = REGIONAL_NETWORK[0]  # Downtown Flagship (lambda=68, CV=0.28)
    curve = sweep_staffing_curve(store.mean_arrival_rate_hr, 4, 11, econ=econ)

    jensen_rows = [
        demonstrate_jensen_inequality(
            store.mean_arrival_rate_hr, store.demand_cv, c, n_draws=1000, econ=econ
        )
        for c in range(5, 11)
    ]
    j_df = pd.DataFrame(jensen_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=180)

    ax1.plot(
        curve["cashiers"],
        curve["det_net_profit_usd"],
        marker="o",
        linewidth=2.2,
        color="#64748b",
        linestyle="--",
        label="Determinista (Sin Colas)",
    )
    ax1.plot(
        curve["cashiers"],
        curve["erlang_net_profit_usd"],
        marker="s",
        linewidth=2.6,
        color="#0284c7",
        label="Erlang-C (Puntual en E[λ])",
    )
    ax1.plot(
        j_df["cashiers"],
        j_df["expected_profit_usd"],
        marker="^",
        linewidth=2.6,
        color="#10b981",
        label="Monte Carlo Estocástico E[Π(λ)]",
    )
    ax1.set_title(f"{store.store_name}: Beneficio Neto Horario vs. Cajeros")
    ax1.set_xlabel("Número de Cajeros Activos (c)")
    ax1.set_ylabel("Beneficio Neto Esperado (USD / hora)")
    ax1.legend(frameon=True)

    x = np.arange(len(j_df))
    w = 0.36
    ax2.bar(
        x - w / 2, j_df["plugin_wq_min"], width=w, color="#38bdf8", label="Plug-in Wq(E[λ])"
    )
    ax2.bar(
        x + w / 2, j_df["expected_wq_min"], width=w, color="#f43f5e", label="Real Estocástico E[Wq(λ)]"
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(int(c)) for c in j_df["cashiers"]])
    ax2.set_title("Trampa de Jensen (Vaughan Cap. 7): E[Wq(λ)] > Wq(E[λ])")
    ax2.set_xlabel("Número de Cajeros Activos (c)")
    ax2.set_ylabel("Tiempo Promedio en Cola (minutos)")
    ax2.axhline(econ.sla_target_wait_min, color="#f59e0b", linestyle=":", linewidth=2, label="SLA 4.0 min")
    ax2.legend(frameon=True)

    fig.tight_layout()
    out = output_dir / "01_deterministic_vs_erlangc_jensen.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_bayesian_uncertainty_and_cvar(
    traffic_df: pd.DataFrame,
    output_dir: Path = REPORTS_FIGURES_DIR,
    econ: StaffingEconomics = DEFAULT_ECONOMICS,
) -> Path:
    """Figure 02: Bayesian Demand Distribution + Monte Carlo Profit Tail & CVaR-95%."""
    output_dir.mkdir(parents=True, exist_ok=True)
    store = REGIONAL_NETWORK[2]  # Airport Express (High Volatility, CV=0.36)
    obs = traffic_df.loc[traffic_df["store_id"] == store.store_id, "observed_arrivals"].to_numpy()

    bayes = fit_bayesian_gamma_poisson(obs)
    rng = np.random.default_rng(42)
    shape_k = 1.0 / max(bayes["predictive_cv"] ** 2, 1e-4)
    scale_theta = bayes["posterior_mean_lambda"] / shape_k
    lam_draws = rng.gamma(shape=shape_k, scale=scale_theta, size=1500)

    prof_c4 = np.array(
        [evaluate_hourly_economics(float(d), 4, econ=econ)["net_profit_usd"] for d in lam_draws]
    )
    prof_c6 = np.array(
        [evaluate_hourly_economics(float(d), 6, econ=econ)["net_profit_usd"] for d in lam_draws]
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=180)
    ax1.hist(obs, bins=18, density=True, alpha=0.55, color="#38bdf8", edgecolor="white", label="Tráfico Histórico Observado")
    ax1.hist(lam_draws, bins=25, density=True, histtype="step", linewidth=2.4, color="#0f172a", label="Predictiva Bayesiana Gamma")
    ax1.axvline(
        bayes["posterior_mean_lambda"],
        color="#10b981",
        linestyle="--",
        linewidth=2,
        label=f"Media Posterior = {bayes['posterior_mean_lambda']:.1f}/h",
    )
    ax1.set_title(f"{store.store_name} (Alta Volatilidad): Incertidumbre de Demanda")
    ax1.set_xlabel("Llegadas por Hora (λ)")
    ax1.set_ylabel("Densidad")
    ax1.legend()

    ax2.hist(prof_c4, bins=30, alpha=0.55, color="#f43f5e", label=f"c=4 Actual (Media ${np.mean(prof_c4):.0f})")
    ax2.hist(prof_c6, bins=30, alpha=0.60, color="#10b981", label=f"c=6 Óptimo (Media ${np.mean(prof_c6):.0f})")
    cvar4 = compute_cvar(prof_c4, alpha=0.05)
    cvar6 = compute_cvar(prof_c6, alpha=0.05)
    ax2.axvline(cvar4, color="#be123c", linestyle="--", linewidth=2, label=f"CVaR 95% (c=4): ${cvar4:.0f}")
    ax2.axvline(cvar6, color="#047857", linestyle="--", linewidth=2, label=f"CVaR 95% (c=6): ${cvar6:.0f}")
    ax2.set_title("Distribución Monte Carlo de Beneficio y Riesgo de Cola (CVaR 95%)")
    ax2.set_xlabel("Beneficio Neto Horario (USD)")
    ax2.set_ylabel("Frecuencia (1,500 escenarios)")
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    out = output_dir / "02_bayesian_demand_uncertainty_and_cvar.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_multistore_milp_redistribution(
    policy_summary: pd.DataFrame,
    alloc_map: dict[str, pd.DataFrame],
    output_dir: Path = REPORTS_FIGURES_DIR,
) -> Path:
    """Figure 03: Regional Policy Benchmark & Per-Store Cashier Redistribution."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=180)

    short_names = ["Status Quo", "Determinista", "Heurística\nVaughan", "MILP Misma\nPlantilla", "MILP Óptimo\nRegional"]
    colors = ["#64748b", "#f43f5e", "#f59e0b", "#0284c7", "#10b981"]
    bars = ax1.bar(short_names, policy_summary["expected_profit_hr_usd"], color=colors, width=0.58)
    for bar, val in zip(bars, policy_summary["expected_profit_hr_usd"], strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 45,
            f"${val:,.0f}/h",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_title("Comparativa de Políticas Regionales (8 Tiendas)")
    ax1.set_ylabel("Beneficio Neto Esperado (USD / hora)")
    ax1.set_ylim(0, float(policy_summary["expected_profit_hr_usd"].max()) * 1.16)

    sq = alloc_map["1. Status Quo (Actual)"].set_index("store_id")
    milp_fix = alloc_map["4. MILP Exacto (Misma Plantilla, Averso al Riesgo)"].set_index("store_id")
    milp_opt = alloc_map["5. MILP Óptimo Regional (Averso al Riesgo + SLA)"].set_index("store_id")
    sids = list(sq.index)
    x = np.arange(len(sids))
    w = 0.26
    ax2.bar(x - w, sq["cashiers"], width=w, color="#94a3b8", label="Actual (36 cajeros)")
    ax2.bar(x, milp_fix["cashiers"], width=w, color="#0284c7", label="MILP Misma Plantilla (36)")
    ax2.bar(x + w, milp_opt["cashiers"], width=w, color="#10b981", label=f"MILP Óptimo ({int(milp_opt['cashiers'].sum())})")
    ax2.set_xticks(x)
    ax2.set_xticklabels(sids)
    ax2.set_title("Redistribución Exacta de Cajeros por Tienda")
    ax2.set_xlabel("Tienda")
    ax2.set_ylabel("Cajeros Asignados")
    ax2.legend()

    fig.tight_layout()
    out = output_dir / "03_multistore_milp_redistribution.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_headcount_frontier(
    network_saa_df: pd.DataFrame,
    output_dir: Path = REPORTS_FIGURES_DIR,
) -> Path:
    """Figure 04: Regional Headcount Frontier (Expected Profit, CVaR-95%, and Average Wait)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    caps = list(range(28, 63, 2))
    rows = []
    for cap in caps:
        _, summ = solve_network_milp(
            network_saa_df, total_headcount_limit=cap, objective_col="certainty_equivalent_usd"
        )
        summ["headcount_cap"] = cap
        rows.append(summ)
    f_df = pd.DataFrame(rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=180)
    ax1.plot(f_df["headcount_cap"], f_df["total_expected_profit_usd"], marker="o", linewidth=2.5, color="#10b981", label="Beneficio Esperado E[Π]")
    ax1.plot(f_df["headcount_cap"], f_df["total_certainty_equivalent_usd"], marker="s", linewidth=2.2, color="#0284c7", label="Equivalente Cierto (Averso al Riesgo)")
    ax1.plot(f_df["headcount_cap"], f_df["total_cvar_95_usd"], marker="^", linewidth=2.0, linestyle="--", color="#f43f5e", label="CVaR 95% (Peor 5% escenarios)")
    ax1.set_title("Frontera Eficiente MILP: Plantilla Regional vs. Valor y Riesgo")
    ax1.set_xlabel("Límite de Plantilla Regional (Cajeros Totales)")
    ax1.set_ylabel("USD / hora (Red de 8 Tiendas)")
    ax1.legend()

    ax2.plot(f_df["headcount_cap"], f_df["avg_expected_wait_min"], marker="o", linewidth=2.5, color="#38bdf8", label="Espera Media Regional")
    ax2.plot(f_df["headcount_cap"], f_df["max_expected_wait_min"], marker="s", linewidth=2.2, color="#f59e0b", label="Espera Peor Tienda")
    ax2.axhline(4.0, color="#10b981", linestyle=":", linewidth=2, label="Meta SLA (4.0 min)")
    ax2.set_title("Compromiso Operativo: Plantilla vs. Tiempo de Espera")
    ax2.set_xlabel("Límite de Plantilla Regional (Cajeros Totales)")
    ax2.set_ylabel("Minutos de Espera en Cola")
    ax2.legend()

    fig.tight_layout()
    out = output_dir / "04_sensitivity_risk_aversion_frontier.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out
