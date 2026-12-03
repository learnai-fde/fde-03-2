"""Strict Pydantic v2 schemas for workflow architecture evaluation."""

from __future__ import annotations

import math
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

ArchitectureOption = Literal[
    "deterministic_pipeline",
    "classifier_plus_template",
    "bounded_graph",
    "open_ended_agent",
]


def _require_non_blank(value: str, field_name: str) -> str:
    """Reject empty or whitespace-only strings."""
    if not value.strip():
        raise ValueError(f"{field_name} must not be blank")
    return value


def _require_finite_non_negative(value: float, field_name: str) -> float:
    """Reject NaN, infinity, and negative floats."""
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{field_name} must be finite and non-negative")
    return value


class WorkflowProfile(BaseModel):
    """Input characteristics and constraints for choosing a workflow pattern."""

    model_config = ConfigDict(extra="forbid", strict=True)

    workflow_name: str = Field(min_length=1)
    steps_known_in_advance: bool
    has_fixed_categories: bool
    requires_dynamic_exploration: bool
    has_external_side_effects: bool = False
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
    estimated_cost_usd: float
    reasons: list[str] = Field(min_length=1)
    trade_offs: list[str] = Field(min_length=1)

    @field_validator("workflow_name")
    @classmethod
    def _validate_workflow_name(cls, value: str) -> str:
        return _require_non_blank(value, "workflow_name")

    @field_validator("estimated_cost_usd")
    @classmethod
    def _validate_cost(cls, value: float) -> float:
        return _require_finite_non_negative(value, "estimated_cost_usd")

    @field_validator("reasons", "trade_offs")
    @classmethod
    def _validate_string_lists(cls, values: list[str], info) -> list[str]:
        cleaned: list[str] = []
        for item in values:
            cleaned.append(_require_non_blank(item, info.field_name))
        return cleaned
