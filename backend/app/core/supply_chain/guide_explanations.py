"""Guide explanations for My Chain and Decision Patterns.

The public entry points stay here so callers can keep importing this module.
"""

from app.core.supply_chain.guide_global import explain_global
from app.core.supply_chain.guide_local import explain_local

__all__ = ["explain_local", "explain_global"]
