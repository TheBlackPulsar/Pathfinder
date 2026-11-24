"""Structured payloads shared by the API, the models and the guide pages."""

from __future__ import annotations

from typing import Callable, TypedDict


class SupplierRow(TypedDict, total=False):
    """One supplier offer. Ratios are 0-1, price is euros, CO2 is kilograms."""

    part_id: int
    part_name: str
    supplier_id: int
    supplier_name: str
    price: float
    reliability: float
    lead_time_days: int
    country_risk: float
    co2_per_unit: float
    discount_threshold: float
    discount_percent: float
    tech_stack: str
    tech_stack_score: float
    norm_system: str
    lat: float
    lng: float
    scout_score: float
    effective_total_cost: float


class CalculatorResult(TypedDict, total=False):
    """Cost and emission totals for one chain. Money is euros, CO2 is kilograms."""

    total_cost: float
    total_co2: float
    max_lead_time: float
    savings: float


class JudgeResult(TypedDict, total=False):
    """Displayed chain risk from 0 (stable) to 1 (critical)."""

    risk_score: float
    risk_score_exact: float
    model_risk: float
    direct_impact: float
    status: str


class EvaluationMeta(TypedDict, total=False):
    applied_mixed_quantities: bool
    total_units: float


class EvaluationResult(TypedDict, total=False):
    """Result of scoring one chain, optionally after optimization."""

    calculator: CalculatorResult
    judge: JudgeResult
    features: dict[str, float]
    meta: EvaluationMeta
    recommended_selection: list[SupplierRow]
    optimization_logs: list[str]
    error: str


class GuideLocalPayload(TypedDict, total=False):
    """Body of the My Chain explanation request."""

    chain: list[SupplierRow]
    candidates: dict[str, list[SupplierRow]]


class GuideLocalResult(TypedDict, total=False):
    error: str
    chain_status: dict[str, str]
    counterfactual: dict[str, object]
    weak_link: dict[str, object]
    forces_by_part: dict[str, dict[str, object]]
    focus_part_id: int


class GuideGlobalResult(TypedDict, total=False):
    error: str
    scope: str
    forces: dict[str, object]
    rules: dict[str, object]
    prototypes: list[dict[str, object]]


OrderQuantityPieces = int | float | None
ProgressCallback = Callable[[int, str], None]
