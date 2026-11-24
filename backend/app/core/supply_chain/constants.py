SCOUT_FEATURES = [
    "price",
    "reliability",
    "lead_time_days",
    "country_risk",
    "co2_per_unit",
    "discount_threshold",
    "discount_percent",
    "tech_stack_score",
]

JUDGE_FEATURES = [
    "tech_diversity",
    "norm_mismatch",
    "max_country_risk",
    "avg_reliability",
    "total_cost_norm",
    "avg_co2_impact",
    "avg_tech_level",
    "risk_reliability_ratio",
    "cost_co2_interaction",
]

# Ordinal scores for the scout's tech_stack_score feature; keep training and features in sync.
TECH_STACK_SCORE_MAP = {
    "Modern_Cloud": 1.0,
    "SAP": 0.8,
    "Oracle": 0.6,
    "Legacy_Excel": 0.2,
}
