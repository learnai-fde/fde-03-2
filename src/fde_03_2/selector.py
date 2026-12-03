"""Deterministic architecture selection and per-run cost estimation."""

from __future__ import annotations

import math

from fde_03_2.schemas import (
    ArchitectureDecision,
    ArchitectureOption,
    WorkflowProfile,
    _require_finite_non_negative,
)

_OPTION_BASE_COST_USD: dict[ArchitectureOption, float] = {
    "deterministic_pipeline": 0.0005,
    "classifier_plus_template": 0.002,
    "bounded_graph": 0.012,
    "open_ended_agent": 0.045,
}


def estimate_run_cost_usd(
    option: ArchitectureOption,
    expected_steps: int = 1,
    side_effect_guard_multiplier: float = 1.0,
) -> float:
    """Estimate per-run cost in USD for a workflow architecture option."""
    if expected_steps < 1:
        raise ValueError("expected_steps must be at least 1")
    _require_finite_non_negative(side_effect_guard_multiplier, "side_effect_guard_multiplier")
    if side_effect_guard_multiplier <= 0.0:
        raise ValueError("side_effect_guard_multiplier must be greater than 0")

    base = _OPTION_BASE_COST_USD[option]
    if option in {"deterministic_pipeline", "classifier_plus_template"}:
        cost = base
    elif option == "bounded_graph":
        cost = base * min(expected_steps, 6)
    else:
        cost = base * expected_steps

    total = cost * side_effect_guard_multiplier
    if not math.isfinite(total):
        raise ValueError("Estimated cost overflowed")
    return round(total, 8)


def recommend_architecture(profile: WorkflowProfile) -> ArchitectureDecision:
    """Select a workflow architecture based on determinism, exploration, and budget."""
    reasons: list[str] = []
    trade_offs: list[str] = []

    if profile.steps_known_in_advance and not profile.requires_dynamic_exploration:
        recommended: ArchitectureOption = "deterministic_pipeline"
        reasons.append("Steps are known in advance without dynamic exploration")
        trade_offs.append("Less adaptable to novel multi-step edge cases than a graph or agent")
    elif profile.has_fixed_categories and not profile.requires_dynamic_exploration:
        recommended = "classifier_plus_template"
        reasons.append("Inputs map to fixed categories with deterministic response templates")
        trade_offs.append("Limited to predefined output patterns and categories")
    elif not profile.requires_dynamic_exploration or profile.max_budget_usd_per_run < 0.03:
        recommended = "bounded_graph"
        reasons.append("Bounded transitions keep step count, latency, and cost predictable")
        trade_offs.append("Requires explicit state transitions and max-step caps up front")
    else:
        recommended = "open_ended_agent"
        reasons.append("Task requires dynamic exploration and fits budget/latency limits")
        trade_offs.append("Higher token variance, harder debugging, and requires strict tool guardrails")

    if profile.has_external_side_effects and recommended == "open_ended_agent":
        recommended = "bounded_graph"
        reasons.append("External side effects favor bounded steps and explicit checkpoints over an open loop")
        trade_offs.append("Requires defining explicit approval or verification nodes in the graph")

    multiplier = 1.25 if profile.has_external_side_effects else 1.0
    steps = 4 if recommended == "bounded_graph" else (6 if recommended == "open_ended_agent" else 1)
    est_cost = estimate_run_cost_usd(
        recommended,
        expected_steps=steps,
        side_effect_guard_multiplier=multiplier,
    )

    if est_cost > profile.max_budget_usd_per_run and recommended != "deterministic_pipeline":
        recommended = (
            "classifier_plus_template"
            if profile.has_fixed_categories
            else "deterministic_pipeline"
        )
        est_cost = estimate_run_cost_usd(
            recommended,
            expected_steps=1,
            side_effect_guard_multiplier=multiplier,
        )
        reasons.append("Downgraded to lower-cost pattern to respect per-run budget ceiling")
        trade_offs.append("Reduces multi-turn flexibility in exchange for predictable per-run cost")

    return ArchitectureDecision(
        workflow_name=profile.workflow_name,
        recommended=recommended,
        estimated_cost_usd=est_cost,
        reasons=reasons,
        trade_offs=trade_offs,
    )
