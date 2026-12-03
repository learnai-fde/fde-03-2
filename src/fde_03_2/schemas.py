"""Strict Pydantic v2 schemas for workflow architecture evaluation."""

from __future__ import annotations

import math
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ArchitectureOption = Literal[
    "deterministic_pipeline",
    "classifier_plus_template",
    "bounded_graph",
    "open_ended_agent",
    "infeasible",
]


def _require_non_blank(value: str, field_name: str) -> str:
    """Reject empty or whitespace-only strings and normalize surrounding whitespace."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be blank")
    return cleaned


def _require_finite_non_negative(value: float, field_name: str) -> float:
    """Reject NaN, infinity, and negative floats."""
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{field_name} must be finite and non-negative")
    return value


def _dedupe_preserve_order(items: list[str], field_name: str) -> list[str]:
    """Normalize non-blank strings and remove duplicates while preserving order."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = _require_non_blank(item, field_name)
        if cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


class WorkflowProfile(BaseModel):
    """Input characteristics and constraints for choosing a workflow pattern."""

    model_config = ConfigDict(extra="forbid", strict=True)

    workflow_name: str = Field(min_length=1)
    steps_known_in_advance: bool
    has_fixed_categories: bool
    requires_dynamic_exploration: bool
    has_bounded_state_space: bool = False
    has_external_side_effects: bool = False
    reversible_side_effects: bool = True
    has_approval_checkpoint: bool = False
    max_budget_usd_per_run: float
    max_latency_ms: float

    @field_validator("workflow_name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        return _require_non_blank(value, "workflow_name")

    @field_validator("max_budget_usd_per_run", "max_latency_ms")
    @classmethod
    def _validate_positive_limits(cls, value: float, info) -> float:
        _require_finite_non_negative(value, info.field_name)
        if value <= 0.0:
            raise ValueError(f"{info.field_name} must be greater than 0")
        return value


class ArchitectureDecision(BaseModel):
    """Structured recommendation comparing workflow options."""

    model_config = ConfigDict(extra="forbid", strict=True)

    workflow_name: str = Field(min_length=1)
    recommended: ArchitectureOption
    feasible: bool
    estimated_cost_usd: float
    estimated_latency_ms: float
    reasons: list[str] = Field(min_length=1)
    trade_offs: list[str] = Field(min_length=1)

    @field_validator("workflow_name")
    @classmethod
    def _validate_workflow_name(cls, value: str) -> str:
        return _require_non_blank(value, "workflow_name")

    @field_validator("estimated_cost_usd", "estimated_latency_ms")
    @classmethod
    def _validate_non_negative_estimates(cls, value: float, info) -> float:
        return _require_finite_non_negative(value, info.field_name)

    @field_validator("reasons", "trade_offs")
    @classmethod
    def _validate_string_lists(cls, values: list[str], info) -> list[str]:
        return _dedupe_preserve_order(values, info.field_name)

    @model_validator(mode="after")
    def _validate_decision_consistency(self) -> "ArchitectureDecision":
        if self.recommended == "infeasible" and self.feasible:
            raise ValueError("recommended='infeasible' requires feasible=False")
        if self.recommended != "infeasible" and not self.feasible:
            raise ValueError("feasible=False requires recommended='infeasible'")
        return self
