from pydantic import BaseModel
from typing import List, Dict, Optional

class SupplierBase(BaseModel):
    """One supplier offer for one part, as stored in the supplier dataset.

    Ratios such as ``reliability`` and ``country_risk`` are fractions from 0 to
    1, ``price`` is in euros per unit and ``co2_per_unit`` is in kilograms.
    ``score`` is filled in only after a model has rated the supplier.
    """

    part_id: int
    supplier_id: int
    supplier_name: str
    price: float
    reliability: float
    lead_time_days: int
    co2_per_unit: float
    country_risk: float
    lat: float
    lon: float
    tech_stack: str
    norm_system: str
    is_good_supplier: int
    score: Optional[float] = None

class EvaluationRequest(BaseModel):
    """Request body that carries the suppliers selected for a chain."""

    selected: List[SupplierBase]