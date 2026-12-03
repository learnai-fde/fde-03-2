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
    """Select a workflow architecture respecting capability, budget, latency, and side-effect rules."""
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

    # Determine functional eligibility before comparing cost or latency.
    # A cheaper architecture is not a valid fallback if it cannot perform the task.
    eligible_options: list[CandidateOption] = []

    if profile.steps_known_in_advance and not profile.requires_dynamic_exploration:
        eligible_options.append("deterministic_pipeline")
    if profile.has_fixed_categories and not profile.requires_dynamic_exploration:
        eligible_options.append("classifier_plus_template")
    if profile.has_bounded_state_space:
        eligible_options.append("bounded_graph")
    if profile.requires_dynamic_exploration and not profile.has_external_side_effects:
        eligible_options.append("open_ended_agent")

    if profile.has_external_side_effects:
        eligible_options = [
            option for option in eligible_options if option != "open_ended_agent"
        ]

    if not eligible_options:
        return ArchitectureDecision(
            workflow_name=profile.workflow_name,
            recommended="infeasible",
            feasible=False,
            estimated_cost_usd=0.0,
            estimated_latency_ms=0.0,
            reasons=[
                "No architecture is eligible for the declared workflow capabilities"
            ],
            trade_offs=[
                "Revisit the workflow requirements or declare a supported execution pattern"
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
    elif profile.has_bounded_state_space:
        preferred = "bounded_graph"
        reasons.append("The workflow has a bounded state space with explicit transitions and checkpoints")
        trade_offs.append("Requires the state space and maximum transitions to be defined up front")
    else:
        preferred = "open_ended_agent"
        reasons.append("The workflow requires dynamic exploration and has no declared bounded state space")
        trade_offs.append("Higher token variance, harder debugging, and requires strict tool guardrails")

    if profile.has_external_side_effects and preferred != "bounded_graph":
        if "bounded_graph" in eligible_options:
            preferred = "bounded_graph"
            reasons.append("External side effects favor bounded steps and explicit checkpoints")
            trade_offs.append("Requires explicit approval or verification nodes in the graph")

    if profile.has_external_side_effects and not profile.reversible_side_effects:
        reasons.append("Irreversible side effects are guarded by a declared approval checkpoint")
        trade_offs.append("Human approval step adds latency before external side effects complete")

    multiplier = _ILLUSTRATIVE_SIDE_EFFECT_MULTIPLIER if profile.has_external_side_effects else 1.0

    preferred_steps = (
        4 if preferred == "bounded_graph" else (6 if preferred == "open_ended_agent" else 1)
    )
    fallback_order: list[tuple[CandidateOption, int]] = [(preferred, preferred_steps)]
    if "bounded_graph" in eligible_options:
        fallback_order.append(("bounded_graph", 2))
    if "classifier_plus_template" in eligible_options:
        fallback_order.append(("classifier_plus_template", 1))
    if "deterministic_pipeline" in eligible_options:
        fallback_order.append(("deterministic_pipeline", 1))
    if "open_ended_agent" in eligible_options:
        fallback_order.append(("open_ended_agent", 6))

    # Deduplicate by (option, steps), retaining distinct eligible configurations.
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

    min_option = ordered_candidates[-1][0]
    min_steps = ordered_candidates[-1][1]
    min_cost = estimate_run_cost_usd(
        min_option,
        expected_steps=min_steps,
        side_effect_guard_multiplier=multiplier,
    )
    min_latency = estimate_run_latency_ms(
        min_option,
        expected_steps=min_steps,
        side_effect_guard_multiplier=multiplier,
    )
    return ArchitectureDecision(
        workflow_name=profile.workflow_name,
        recommended="infeasible",
        feasible=False,
        estimated_cost_usd=min_cost,
        estimated_latency_ms=min_latency,
        reasons=[
            f"No eligible architecture meets budget (${profile.max_budget_usd_per_run}) and latency ({profile.max_latency_ms} ms) limits; lowest-cost eligible estimate ({min_option}) is ${min_cost} and {min_latency} ms"
        ],
        trade_offs=[
            "Revisit the budget ceiling, latency SLA, or workflow requirements before deploying"
        ],
    )
