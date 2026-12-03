"""Constraint-aware architecture selection and illustrative cost/latency estimation."""

from __future__ import annotations

import math
from typing import Literal

from fde_03_2.schemas import (
    ArchitectureDecision,
    ArchitectureOption,
    WorkflowProfile,
    _require_finite_non_negative,
)

CandidateOption = Literal[
    "deterministic_pipeline",
    "classifier_plus_template",
    "bounded_graph",
    "open_ended_agent",
]

# Illustrative teaching assumptions only, not measured production prices or SLAs.
_OPTION_BASE_COST_USD: dict[CandidateOption, float] = {
    "deterministic_pipeline": 0.0005,
    "classifier_plus_template": 0.002,
    "bounded_graph": 0.012,
    "open_ended_agent": 0.045,
}

_OPTION_BASE_LATENCY_MS: dict[CandidateOption, float] = {
    "deterministic_pipeline": 120.0,
    "classifier_plus_template": 350.0,
    "bounded_graph": 1400.0,
    "open_ended_agent": 4200.0,
}

# Illustrative teaching assumption: 1.25x (25% increase) when external side effects are present.
_ILLUSTRATIVE_SIDE_EFFECT_MULTIPLIER = 1.25
_MAX_REASONABLE_MULTIPLIER = 100.0
_MAX_EXPECTED_STEPS = 1000


def _validate_positive_int_steps(expected_steps: int) -> int:
    if isinstance(expected_steps, bool) or not isinstance(expected_steps, int):
        raise ValueError("expected_steps must be a positive integer (not bool or float)")
    if expected_steps < 1:
        raise ValueError("expected_steps must be at least 1")
    if expected_steps > _MAX_EXPECTED_STEPS:
        raise ValueError(f"expected_steps must not exceed {_MAX_EXPECTED_STEPS}")
    return expected_steps


def _validate_multiplier(multiplier: float, name: str) -> float:
    if isinstance(multiplier, bool) or not isinstance(multiplier, (int, float)):
        raise ValueError(f"{name} must be a finite positive number (not bool)")
    try:
        numeric_multiplier = float(multiplier)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite positive number") from exc
    _require_finite_non_negative(numeric_multiplier, name)
    if numeric_multiplier <= 0.0:
        raise ValueError(f"{name} must be greater than 0")
    if numeric_multiplier > _MAX_REASONABLE_MULTIPLIER:
        raise ValueError(f"{name} exceeds maximum allowed value ({_MAX_REASONABLE_MULTIPLIER})")
    return numeric_multiplier


def estimate_run_cost_usd(
    option: CandidateOption,
    expected_steps: int = 1,
    side_effect_guard_multiplier: float = 1.0,
) -> float:
    """Estimate illustrative per-run cost in USD for a candidate workflow option."""
    steps = _validate_positive_int_steps(expected_steps)
    mult = _validate_multiplier(side_effect_guard_multiplier, "side_effect_guard_multiplier")

    base = _OPTION_BASE_COST_USD[option]
    if option in {"deterministic_pipeline", "classifier_plus_template"}:
        cost = base
    elif option == "bounded_graph":
        cost = base * min(steps, 6)
    else:
        cost = base * steps

    try:
        total = cost * mult
    except OverflowError as exc:
        raise ValueError("Estimated cost overflowed") from exc
    if not math.isfinite(total):
        raise ValueError("Estimated cost overflowed")
    return round(total, 8)


def estimate_run_latency_ms(
    option: CandidateOption,
    expected_steps: int = 1,
    side_effect_guard_multiplier: float = 1.0,
) -> float:
    """Estimate illustrative per-run latency in ms for a candidate workflow option."""
    steps = _validate_positive_int_steps(expected_steps)
    mult = _validate_multiplier(side_effect_guard_multiplier, "side_effect_guard_multiplier")

    base = _OPTION_BASE_LATENCY_MS[option]
    if option in {"deterministic_pipeline", "classifier_plus_template"}:
        latency = base
    elif option == "bounded_graph":
        latency = base + (250.0 * min(steps - 1, 5))
    else:
        latency = base + (750.0 * (steps - 1))

    try:
        total = latency * mult
    except OverflowError as exc:
        raise ValueError("Estimated latency overflowed") from exc
    if not math.isfinite(total):
        raise ValueError("Estimated latency overflowed")
    return round(total, 4)


def _fits_constraints(
    cost_usd: float,
    latency_ms: float,
    profile: WorkflowProfile,
) -> bool:
    return (
        cost_usd <= profile.max_budget_usd_per_run
        and latency_ms <= profile.max_latency_ms
    )


def recommend_architecture(profile: WorkflowProfile) -> ArchitectureDecision:
    """Select a workflow architecture respecting budget, latency, and side-effect rules."""
    reasons: list[str] = []
    trade_offs: list[str] = []

    if (
        profile.has_external_side_effects
        and not profile.reversible_side_effects
        and not profile.has_approval_checkpoint
    ):
        return ArchitectureDecision(
            workflow_name=profile.workflow_name,
            recommended="infeasible",
            feasible=False,
            estimated_cost_usd=0.0,
            estimated_latency_ms=0.0,
            reasons=[
                "Irreversible external side effects require an approval checkpoint before execution"
            ],
            trade_offs=[
                "No architecture meets the supplied safety constraints without adding approval or reversibility"
            ],
        )

    if profile.steps_known_in_advance and not profile.requires_dynamic_exploration:
        preferred: CandidateOption = "deterministic_pipeline"
        reasons.append("Steps are known in advance without dynamic exploration")
        trade_offs.append("Less adaptable to novel multi-step edge cases than a graph or agent")
    elif profile.has_fixed_categories and not profile.requires_dynamic_exploration:
        preferred = "classifier_plus_template"
        reasons.append("Inputs map to fixed categories with deterministic response templates")
        trade_offs.append("Limited to predefined output patterns and categories")
    elif not profile.requires_dynamic_exploration or profile.max_budget_usd_per_run < 0.03:
        preferred = "bounded_graph"
        reasons.append("Bounded transitions keep step count, latency, and cost predictable")
        trade_offs.append("Requires explicit state transitions and max-step caps up front")
    else:
        preferred = "open_ended_agent"
        reasons.append("Task requires dynamic exploration and fits initial budget and latency expectations")
        trade_offs.append("Higher token variance, harder debugging, and requires strict tool guardrails")

    if profile.has_external_side_effects and preferred == "open_ended_agent":
        preferred = "bounded_graph"
        reasons.append("External side effects favor bounded steps and explicit checkpoints over an open loop")
        trade_offs.append("Requires explicit approval or verification nodes in the graph")

    if profile.has_external_side_effects and not profile.reversible_side_effects:
        reasons.append("Irreversible side effects are guarded by a declared approval checkpoint")
        trade_offs.append("Human approval step adds latency before external side effects complete")

    multiplier = _ILLUSTRATIVE_SIDE_EFFECT_MULTIPLIER if profile.has_external_side_effects else 1.0
    fallback_order: list[tuple[CandidateOption, int]] = [
        (
            preferred,
            4 if preferred == "bounded_graph" else (6 if preferred == "open_ended_agent" else 1),
        ),
        ("bounded_graph", 2),
        ("classifier_plus_template", 1),
        ("deterministic_pipeline", 1),
    ]

    # Deduplicate by (option, steps) so distinct step configurations remain available.
    seen_candidates: set[tuple[CandidateOption, int]] = set()
    ordered_candidates: list[tuple[CandidateOption, int]] = []
    for opt, steps in fallback_order:
        candidate = (opt, steps)
        if candidate not in seen_candidates:
            seen_candidates.add(candidate)
            ordered_candidates.append(candidate)

    for index, (candidate_opt, steps) in enumerate(ordered_candidates):
        est_cost = estimate_run_cost_usd(
            candidate_opt,
            expected_steps=steps,
            side_effect_guard_multiplier=multiplier,
        )
        est_latency = estimate_run_latency_ms(
            candidate_opt,
            expected_steps=steps,
            side_effect_guard_multiplier=multiplier,
        )
        if _fits_constraints(est_cost, est_latency, profile):
            if index > 0:
                reasons.append(
                    f"Selected {candidate_opt} to satisfy per-run budget (${profile.max_budget_usd_per_run}) and latency ({profile.max_latency_ms} ms) limits"
                )
                trade_offs.append(
                    "Reduces multi-step flexibility in exchange for meeting cost and latency ceilings"
                )
            return ArchitectureDecision(
                workflow_name=profile.workflow_name,
                recommended=candidate_opt,
                feasible=True,
                estimated_cost_usd=est_cost,
                estimated_latency_ms=est_latency,
                reasons=reasons,
                trade_offs=trade_offs,
            )

    min_cost = estimate_run_cost_usd(
        "deterministic_pipeline",
        expected_steps=1,
        side_effect_guard_multiplier=multiplier,
    )
    min_latency = estimate_run_latency_ms(
        "deterministic_pipeline",
        expected_steps=1,
        side_effect_guard_multiplier=multiplier,
    )
    return ArchitectureDecision(
        workflow_name=profile.workflow_name,
        recommended="infeasible",
        feasible=False,
        estimated_cost_usd=min_cost,
        estimated_latency_ms=min_latency,
        reasons=[
            f"No architecture meets budget (${profile.max_budget_usd_per_run}) and latency ({profile.max_latency_ms} ms) limits; minimum illustrative estimate is ${min_cost} and {min_latency} ms"
        ],
        trade_offs=[
            "Revisit the budget ceiling, latency SLA, or workflow requirements before deploying"
        ],
    )
