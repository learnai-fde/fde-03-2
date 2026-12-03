"""FDE Module 03.2: When Not to Use Open-Ended Agents."""

from fde_03_2.schemas import (
    ArchitectureDecision,
    ArchitectureOption,
    WorkflowProfile,
)
from fde_03_2.selector import (
    estimate_run_cost_usd,
    recommend_architecture,
)

__all__ = [
    "ArchitectureDecision",
    "ArchitectureOption",
    "WorkflowProfile",
    "estimate_run_cost_usd",
    "recommend_architecture",
]
