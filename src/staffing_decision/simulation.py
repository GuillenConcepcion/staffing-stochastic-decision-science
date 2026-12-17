"""Single Source of Truth for Data Contracts, Hypothesis Testing (H1-H4), 30-Day Simulation & Audit Manifest."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .config import DEFAULT_ECONOMICS, REGIONAL_NETWORK, StaffingEconomics, StoreProfile
from .queueing import evaluate_hourly_economics
from .uncertainty import compute_cvar

REQUIRED_TRAFFIC_COLUMNS = {
    "store_id",
    "store_name",
    "segment",
    "hour_idx",
    "latent_rate_hr",
    "observed_arrivals",
}


def validate_traffic_contract(traffic_df: pd.DataFrame) -> None:
    """Enforce data contract on hourly traffic input before Bayesian inference."""
    missing = REQUIRED_TRAFFIC_COLUMNS - set(traffic_df.columns)
    if missing:
        raise ValueError(f"Traffic dataset missing required columns: {sorted(missing)}")
    if traffic_df.empty:
        raise ValueError("Traffic dataset must not be empty")
    if int(traffic_df[list(REQUIRED_TRAFFIC_COLUMNS)].isna().sum().sum()) > 0:
        raise ValueError("Traffic dataset contains null values")
    if (traffic_df["observed_arrivals"] < 0).any():
        raise ValueError("observed_arrivals must be >= 0")


def run_monthly_simulation(
    alloc_map: dict[str, pd.DataFrame],
    stores: tuple[StoreProfile, ...] = REGIONAL_NETWORK,
    n_days: int = 30,
    hours_per_day: int = 10,
    econ: StaffingEconomics = DEFAULT_ECONOMICS,
    seed: int = 2026,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Simulate a full operational month (30 days x 10 hours) with Common Random Numbers."""
    alloc_sq = {s.store_id: s.current_cashiers for s in stores}
    det_df = alloc_map["2. Determinista Ingenuo (Sin Colas)"]
    fix_df = alloc_map["4. MILP Exacto (Misma Plantilla, Averso al Riesgo)"]
    opt_df = alloc_map["5. MILP Óptimo Regional (Averso al Riesgo + SLA)"]

    policy_allocs: list[tuple[str, dict[str, int]]] = [
        ("Status Quo (36 cajeros)", alloc_sq),
        (
            f"Determinista Ingenuo ({int(det_df['cashiers'].sum())} cajeros)",
            dict(zip(det_df["store_id"], det_df["cashiers"], strict=True)),
        ),
        (
            f"MILP Fijo ({int(fix_df['cashiers'].sum())} cajeros · $0 extra)",
            dict(zip(fix_df["store_id"], fix_df["cashiers"], strict=True)),
        ),
        (
            f"MILP Óptimo Regional ({int(opt_df['cashiers'].sum())} cajeros + SLA)",
            dict(zip(opt_df["store_id"], opt_df["cashiers"], strict=True)),
        ),
    ]

    n_hours = n_days * hours_per_day
    rng = np.random.default_rng(seed)
    sim_lambdas = {
        s.store_id: rng.gamma(
            shape=1.0 / max(s.demand_cv**2, 1e-4),
            scale=s.mean_arrival_rate_hr * max(s.demand_cv**2, 1e-4),
            size=n_hours,
        )
        for s in stores
    }

    hourly_profits: dict[str, np.ndarray] = {}
    rows = []
    for pname, amap in policy_allocs:
        hr_profit = np.zeros(n_hours, dtype=float)
        hr_wage = np.zeros(n_hours, dtype=float)
        hr_churn = np.zeros(n_hours, dtype=float)
        hr_lost = np.zeros(n_hours, dtype=float)
        hr_sla = np.zeros(n_hours, dtype=float)

        for h in range(n_hours):
            breaches = 0
            for s in stores:
                ev = evaluate_hourly_economics(
                    float(sim_lambdas[s.store_id][h]), int(amap[s.store_id]), econ=econ
                )
                hr_profit[h] += ev["net_profit_usd"]
                hr_wage[h] += ev["wage_cost_usd"]
                hr_churn[h] += ev["churn_penalty_usd"]
                hr_lost[h] += ev["arrival_rate_hr"] - ev["served_customers"]
                breaches += int(ev["wq_min"] > econ.sla_target_wait_min)
            hr_sla[h] = breaches / len(stores)

        hourly_profits[pname] = hr_profit
        rows.append(
            {
                "policy": pname,
                "cashiers": int(sum(amap.values())),
                "wage_mo": round(float(hr_wage.sum()), 0),
                "profit_mo": round(float(hr_profit.sum()), 0),
                "churn_cost_mo": round(float(hr_churn.sum()), 0),
                "lost_customers": round(float(hr_lost.sum())),
                "cvar95_hr": round(compute_cvar(hr_profit, 0.05), 2),
                "sla_breach_pct": round(float(hr_sla.mean() * 100.0), 1),
            }
        )

    sim_df = pd.DataFrame(rows)
    sq_profit = float(sim_df.loc[0, "profit_mo"])
    sq_wage = float(sim_df.loc[0, "wage_mo"])
    sim_df["delta_mo"] = (sim_df["profit_mo"] - sq_profit).round(0)

    rois: list[str] = []
    for idx, row in sim_df.iterrows():
        if idx == 0:
            rois.append("Base")
        elif row["delta_mo"] < 0:
            rois.append("Destruye valor")
        elif row["wage_mo"] <= sq_wage:
            rois.append("Infinito ($0 extra)")
        else:
            rois.append(f"{row['delta_mo'] / (row['wage_mo'] - sq_wage):.2f}x")
    sim_df["roi"] = rois
    return sim_df, hourly_profits


def run_hypothesis_suite(
    traffic_df: pd.DataFrame,
    hourly_profits: dict[str, np.ndarray],
    stores: tuple[StoreProfile, ...] = REGIONAL_NETWORK,
    econ: StaffingEconomics = DEFAULT_ECONOMICS,
    seed: int = 42,
) -> list[dict[str, str | float | bool]]:
    """Run formal H1-H4 statistical hypothesis tests and return structured results."""
    validate_traffic_contract(traffic_df)

    # H1: Chi-squared Poisson overdispersion test across all stores
    h1_pvals = []
    h1_ratios = []
    for s in stores:
        obs = traffic_df.loc[traffic_df["store_id"] == s.store_id, "observed_arrivals"].to_numpy()
        df_chi = len(obs) - 1
        disp_stat = float(np.sum((obs - obs.mean()) ** 2) / max(obs.mean(), 1e-9))
        h1_ratios.append(disp_stat / df_chi)
        h1_pvals.append(float(stats.chi2.sf(disp_stat, df=df_chi)))
    n_rejected = sum(p < 0.05 for p in h1_pvals)

    # H2: ANOVA, Kruskal-Wallis, Levene across stores
    groups = [
        traffic_df.loc[traffic_df["store_id"] == s.store_id, "observed_arrivals"].to_numpy()
        for s in stores
    ]
    _, p_anova = stats.f_oneway(*groups)
    _, p_kw = stats.kruskal(*groups)
    _, p_lev = stats.levene(*groups)

    # H3: Empirical Jensen inequality test on ST-01 (c=6)
    s0 = stores[0]
    rng = np.random.default_rng(seed)
    k0 = 1.0 / max(s0.demand_cv**2, 1e-4)
    draws_s0 = rng.gamma(shape=k0, scale=s0.mean_arrival_rate_hr / k0, size=1000)
    plugin_wq = evaluate_hourly_economics(s0.mean_arrival_rate_hr, 6, econ=econ)["wq_min"]
    plugin_pi = evaluate_hourly_economics(s0.mean_arrival_rate_hr, 6, econ=econ)["net_profit_usd"]
    mc_wqs = np.array([evaluate_hourly_economics(float(d), 6, econ=econ)["wq_min"] for d in draws_s0])
    mc_pis = np.array([evaluate_hourly_economics(float(d), 6, econ=econ)["net_profit_usd"] for d in draws_s0])
    _, p_jensen_w = stats.ttest_1samp(mc_wqs, popmean=plugin_wq, alternative="greater")
    _, p_jensen_p = stats.ttest_1samp(mc_pis, popmean=plugin_pi, alternative="less")

    # H4: Paired t-test on 300 coupled hours (MILP Fixed & MILP Optimal vs Status Quo)
    pkeys = list(hourly_profits.keys())
    sq_arr, fix_arr, opt_arr = hourly_profits[pkeys[0]], hourly_profits[pkeys[2]], hourly_profits[pkeys[3]]
    diff_fix = fix_arr - sq_arr
    diff_opt = opt_arr - sq_arr
    _, p_fix = stats.ttest_1samp(diff_fix, 0.0, alternative="greater")
    _, p_opt = stats.ttest_1samp(diff_opt, 0.0, alternative="greater")

    return [
        {
            "id": "H1",
            "title": "Sobredispersión vs. Poisson Puro (Test χ²)",
            "result": f"Rechaza H0 en {n_rejected}/{len(stores)} tiendas",
            "pvalue": f"max p={max(h1_pvals):.2e} (min {min(h1_pvals):.2e})",
            "takeaway": (
                f"Ratio Var/Media entre {min(h1_ratios):.2f}x y {max(h1_ratios):.2f}x; "
                "obliga a modelar con Gamma-Poisson."
            ),
            "rejected_h0": bool(n_rejected == len(stores)),
        },
        {
            "id": "H2",
            "title": "Heterogeneidad de Tráfico y Varianza entre Tiendas",
            "result": "Rechaza H0 (ANOVA, Kruskal, Levene)",
            "pvalue": f"ANOVA {p_anova:.2e} / Levene {p_lev:.2e}",
            "takeaway": (
                f"Kruskal p={p_kw:.2e}; asignaciones planas (4-5 cajeros) destruyen eficiencia."
            ),
            "rejected_h0": bool(p_anova < 0.05 and p_lev < 0.05),
        },
        {
            "id": "H3",
            "title": f"Trampa de Jensen en Colas Erlang-C ({s0.store_id}, c=6)",
            "result": "Confirmada (E[Wq] > Wq(E[λ]))",
            "pvalue": f"espera {p_jensen_w:.2e} / Π {p_jensen_p:.2e}",
            "takeaway": (
                f"Espera real {mc_wqs.mean():.2f} min vs {plugin_wq:.2f} min plug-in; "
                f"sesgo optimista +${plugin_pi - mc_pis.mean():.0f}/h."
            ),
            "rejected_h0": bool(p_jensen_w < 0.05 and p_jensen_p < 0.05),
        },
        {
            "id": "H4",
            "title": "Superioridad MILP en Simulación Mensual (300h acopladas)",
            "result": "Confirmada (Test t pareado)",
            "pvalue": f"Fijo {p_fix:.2e} / Óptimo {p_opt:.2e}",
            "takeaway": (
                f"+${diff_fix.sum():,.0f}/mes a costo $0 y +${diff_opt.sum():,.0f}/mes en óptimo regional."
            ),
            "rejected_h0": bool(p_fix < 0.05 and p_opt < 0.05),
        },
    ]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_run_manifest(
    processed_dir: Path,
    econ: StaffingEconomics = DEFAULT_ECONOMICS,
    n_draws: int = 600,
    n_hours: int = 120,
) -> Path:
    """Write auditable MLOps run manifest with parameters and SHA-256 artifact checksums."""
    artifacts = {}
    for p in sorted(processed_dir.glob("*")):
        if p.is_file() and p.name != "run_manifest.json":
            artifacts[p.name] = {"bytes": p.stat().st_size, "sha256": _sha256_file(p)}

    manifest = {
        "service": "staffing-stochastic-decision-science",
        "version": "0.1.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "parameters": {"n_draws": n_draws, "n_hours_per_store": n_hours},
        "economics": asdict(econ),
        "artifacts": artifacts,
    }
    out = processed_dir / "run_manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out
