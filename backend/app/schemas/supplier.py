from pydantic import BaseModel
from typing import List, Dict, Optional

class SupplierBase(BaseModel):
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
    selected: List[SupplierBase]