"""FastAPI Decision Service for Stochastic Store & Multi-Store Network Staffing Optimization."""

from __future__ import annotations

import json
import logging
import time

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, model_validator

from .config import DEFAULT_ECONOMICS, StoreProfile
from .dashboard import DEFAULT_DASHBOARD_PATH
from .optimization import evaluate_store_monte_carlo_saa, solve_network_milp

logger = logging.getLogger("staffing_decision.api")


class StoreOptimizationRequest(BaseModel):
    """Pydantic V2 request contract for single-store stochastic staffing optimization."""

    store_id: str = Field(default="CUSTOM-01")
    store_name: str = Field(default="Custom Retail Store")
    mean_arrival_rate_hr: float = Field(gt=1.0, le=250.0, default=55.0)
    demand_cv: float = Field(ge=0.05, le=0.80, default=0.25)
    current_cashiers: int = Field(ge=1, le=20, default=5)
    min_cashiers: int = Field(ge=1, le=15, default=2)
    max_cashiers: int = Field(ge=2, le=20, default=12)
    n_draws: int = Field(ge=100, le=2000, default=400)

    @model_validator(mode="after")
    def _validate_cashier_bounds(self) -> StoreOptimizationRequest:
        if self.min_cashiers > self.max_cashiers:
            raise ValueError("min_cashiers must be <= max_cashiers")
        return self


class StoreOptimizationResponse(BaseModel):
    """Structured stochastic staffing recommendation."""

    store_id: str
    recommended_cashiers: int
    expected_profit_hr_usd: float
    certainty_equivalent_hr_usd: float
    cvar_95_hr_usd: float
    expected_wait_min: float
    sla_breach_prob: float
    hourly_wage_usd: float


class NetworkOptimizationRequest(BaseModel):
    """Multi-store MILP optimization contract with regional headcount cap & SLA guardrail."""

    stores: list[StoreOptimizationRequest] = Field(min_length=1, max_length=50)
    total_headcount_limit: int = Field(ge=1, le=500)
    max_sla_breach_prob: float | None = Field(default=0.05, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_network_feasibility(self) -> NetworkOptimizationRequest:
        min_required = sum(s.min_cashiers for s in self.stores)
        if self.total_headcount_limit < min_required:
            raise ValueError(
                f"total_headcount_limit ({self.total_headcount_limit}) < sum(min_cashiers) ({min_required})"
            )
        return self


class NetworkOptimizationResponse(BaseModel):
    """Multi-store MILP allocation and aggregated regional KPIs."""

    total_cashiers: int
    total_hourly_wage_usd: float
    total_expected_profit_hr_usd: float
    total_certainty_equivalent_hr_usd: float
    total_cvar_95_hr_usd: float
    avg_expected_wait_min: float
    avg_sla_breach_prob: float
    allocations: list[StoreOptimizationResponse]


def create_app() -> FastAPI:
    app = FastAPI(
        title="Stochastic Store Staffing Decision API",
        version="1.1.0",
        description="Vaughan Chapters 5-8: Fermi, Erlang-C, Bayesian Uncertainty, Monte Carlo SAA & MILP.",
    )

    @app.middleware("http")
    async def add_timing_and_structured_logging(request: Request, call_next):  # type: ignore[no-untyped-def]
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        logger.info(
            json.dumps(
                {
                    "event": "http_request",
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": elapsed_ms,
                }
            )
        )
        return response

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "staffing-stochastic-decision-api", "version": "1.1.0"}

    @app.get("/dashboard", response_class=HTMLResponse)
    def serve_dashboard() -> HTMLResponse:
        if not DEFAULT_DASHBOARD_PATH.exists():
            raise HTTPException(
                status_code=404,
                detail="Dashboard not generated yet. Run `uv run python -m staffing_decision.cli`.",
            )
        return HTMLResponse(content=DEFAULT_DASHBOARD_PATH.read_text(encoding="utf-8"))

    @app.post("/v1/optimize-store", response_model=StoreOptimizationResponse)
    def optimize_store(req: StoreOptimizationRequest) -> StoreOptimizationResponse:
        store = StoreProfile(
            store_id=req.store_id,
            store_name=req.store_name,
            segment="API",
            mean_arrival_rate_hr=req.mean_arrival_rate_hr,
            demand_cv=req.demand_cv,
            current_cashiers=req.current_cashiers,
            min_cashiers=req.min_cashiers,
            max_cashiers=req.max_cashiers,
        )
        grid = evaluate_store_monte_carlo_saa(
            store, observed_arrivals=None, n_draws=req.n_draws, econ=DEFAULT_ECONOMICS
        )
        best = grid.loc[grid["certainty_equivalent_usd"].idxmax()]
        return StoreOptimizationResponse(
            store_id=req.store_id,
            recommended_cashiers=int(best["cashiers"]),
            expected_profit_hr_usd=round(float(best["expected_profit_usd"]), 2),
            certainty_equivalent_hr_usd=round(float(best["certainty_equivalent_usd"]), 2),
            cvar_95_hr_usd=round(float(best["cvar_95_profit_usd"]), 2),
            expected_wait_min=round(float(best["expected_wait_min"]), 2),
            sla_breach_prob=round(float(best["sla_breach_prob"]), 4),
            hourly_wage_usd=round(float(best["wage_cost_usd"]), 2),
        )

    @app.post("/v1/optimize-network", response_model=NetworkOptimizationResponse)
    def optimize_network(req: NetworkOptimizationRequest) -> NetworkOptimizationResponse:
        frames = []
        for item in req.stores:
            profile = StoreProfile(
                store_id=item.store_id,
                store_name=item.store_name,
                segment="API",
                mean_arrival_rate_hr=item.mean_arrival_rate_hr,
                demand_cv=item.demand_cv,
                current_cashiers=item.current_cashiers,
                min_cashiers=item.min_cashiers,
                max_cashiers=item.max_cashiers,
            )
            frames.append(
                evaluate_store_monte_carlo_saa(
                    profile, observed_arrivals=None, n_draws=item.n_draws, econ=DEFAULT_ECONOMICS
                )
            )
        network_saa = pd.concat(frames, ignore_index=True)
        alloc, summary = solve_network_milp(
            network_saa,
            total_headcount_limit=req.total_headcount_limit,
            objective_col="certainty_equivalent_usd",
            max_sla_breach_prob=req.max_sla_breach_prob,
        )
        allocations = [
            StoreOptimizationResponse(
                store_id=str(row["store_id"]),
                recommended_cashiers=int(row["cashiers"]),
                expected_profit_hr_usd=round(float(row["expected_profit_usd"]), 2),
                certainty_equivalent_hr_usd=round(float(row["certainty_equivalent_usd"]), 2),
                cvar_95_hr_usd=round(float(row["cvar_95_profit_usd"]), 2),
                expected_wait_min=round(float(row["expected_wait_min"]), 2),
                sla_breach_prob=round(float(row["sla_breach_prob"]), 4),
                hourly_wage_usd=round(float(row["wage_cost_usd"]), 2),
            )
            for _, row in alloc.iterrows()
        ]
        return NetworkOptimizationResponse(
            total_cashiers=int(summary["total_cashiers"]),
            total_hourly_wage_usd=round(float(summary["total_hourly_wage_usd"]), 2),
            total_expected_profit_hr_usd=round(float(summary["total_expected_profit_usd"]), 2),
            total_certainty_equivalent_hr_usd=round(float(summary["total_certainty_equivalent_usd"]), 2),
            total_cvar_95_hr_usd=round(float(summary["total_cvar_95_usd"]), 2),
            avg_expected_wait_min=round(float(summary["avg_expected_wait_min"]), 2),
            avg_sla_breach_prob=round(float(summary["avg_sla_breach_prob"]), 4),
            allocations=allocations,
        )

    return app


app = create_app()
