"""Tests for workflow architecture selection and illustrative cost/latency estimation."""

import pytest
from pydantic import ValidationError

from fde_03_2.schemas import ArchitectureDecision, WorkflowProfile
from fde_03_2.selector import (
    estimate_run_cost_usd,
    estimate_run_latency_ms,
    recommend_architecture,
)


def test_prefers_deterministic_pipeline_when_steps_are_known() -> None:
    profile = WorkflowProfile(
        workflow_name="  shipment_status_lookup  ",
        steps_known_in_advance=True,
        has_fixed_categories=False,
        requires_dynamic_exploration=False,
        max_budget_usd_per_run=0.10,
        max_latency_ms=1000.0,
    )
    decision = recommend_architecture(profile)
    assert decision.workflow_name == "shipment_status_lookup"
    assert decision.recommended == "deterministic_pipeline"
    assert decision.feasible is True
    assert decision.estimated_cost_usd == 0.0005
    assert decision.estimated_latency_ms == 120.0


def test_prefers_classifier_plus_template_for_fixed_categories() -> None:
    profile = WorkflowProfile(
        workflow_name="ticket_ack_router",
        steps_known_in_advance=False,
        has_fixed_categories=True,
        requires_dynamic_exploration=False,
        max_budget_usd_per_run=0.10,
        max_latency_ms=1500.0,
    )
    decision = recommend_architecture(profile)
    assert decision.recommended == "classifier_plus_template"
    assert decision.feasible is True
    assert decision.estimated_cost_usd == 0.002
    assert decision.estimated_latency_ms == 350.0


def test_evaluates_lower_step_bounded_graph_fallback_and_downgrades() -> None:
    profile = WorkflowProfile(
        workflow_name="bounded_triage",
        steps_known_in_advance=False,
        has_fixed_categories=False,
        requires_dynamic_exploration=True,
        has_bounded_state_space=True,
        max_budget_usd_per_run=0.025,
        max_latency_ms=1700.0,
    )
    decision = recommend_architecture(profile)
    assert decision.recommended == "bounded_graph"
    assert decision.feasible is True
    assert decision.estimated_cost_usd == 0.024
    assert decision.estimated_latency_ms == 1650.0


def test_downgrades_when_preferred_exceeds_latency_or_budget() -> None:
    profile = WorkflowProfile(
        workflow_name="fast_exception_check",
        steps_known_in_advance=False,
        has_fixed_categories=True,
        requires_dynamic_exploration=False,
        has_bounded_state_space=True,
        max_budget_usd_per_run=0.10,
        max_latency_ms=500.0,
    )
    decision = recommend_architecture(profile)
    assert decision.recommended == "classifier_plus_template"
    assert decision.feasible is True
    assert decision.estimated_cost_usd <= profile.max_budget_usd_per_run
    assert decision.estimated_latency_ms <= profile.max_latency_ms


def test_external_side_effects_with_unbounded_state_space_returns_infeasible() -> None:
    profile = WorkflowProfile(
        workflow_name="unbounded_side_effect",
        steps_known_in_advance=True,
        has_fixed_categories=False,
        requires_dynamic_exploration=False,
        has_bounded_state_space=False,
        has_external_side_effects=True,
        max_budget_usd_per_run=1.0,
        max_latency_ms=10000.0,
    )
    decision = recommend_architecture(profile)
    assert decision.recommended == "infeasible"
    assert decision.feasible is False


def test_external_side_effects_never_selects_open_ended_agent() -> None:
    profile = WorkflowProfile(
        workflow_name="exploratory_side_effect",
        steps_known_in_advance=False,
        has_fixed_categories=False,
        requires_dynamic_exploration=True,
        has_bounded_state_space=True,
        has_external_side_effects=True,
        reversible_side_effects=True,
        max_budget_usd_per_run=5.0,
        max_latency_ms=20000.0,
    )
    decision = recommend_architecture(profile)
    assert decision.recommended != "open_ended_agent"
    assert decision.recommended == "bounded_graph"
    assert decision.feasible is True


def test_irreversible_side_effects_without_approval_returns_infeasible() -> None:
    profile = WorkflowProfile(
        workflow_name="wire_transfer_release",
        steps_known_in_advance=False,
        has_fixed_categories=False,
        requires_dynamic_exploration=True,
        has_bounded_state_space=True,
        has_external_side_effects=True,
        reversible_side_effects=False,
        has_approval_checkpoint=False,
        max_budget_usd_per_run=1.0,
        max_latency_ms=10000.0,
    )
    decision = recommend_architecture(profile)
    assert decision.recommended == "infeasible"
    assert decision.feasible is False


def test_infeasible_reports_lowest_cost_eligible_candidate() -> None:
    # Pipeline (1 step) costs 0.0005; classifier (1 step) costs 0.002; open-ended agent (6 steps) costs 0.27.
    # Setting budget at 0.001 makes deterministic_pipeline the lowest-cost eligible candidate.
    profile = WorkflowProfile(
        workflow_name="tight_budget_multi_path",
        steps_known_in_advance=True,
        has_fixed_categories=True,
        requires_dynamic_exploration=False,
        has_bounded_state_space=False,
        max_budget_usd_per_run=0.0001,
        max_latency_ms=10000.0,
    )
    decision = recommend_architecture(profile)
    assert decision.recommended == "infeasible"
    assert decision.feasible is False
    assert decision.estimated_cost_usd == 0.0005
    assert "deterministic_pipeline" in decision.reasons[0]


def test_strict_step_and_multiplier_validation_and_decision_model() -> None:
    for bad_steps in (True, False, 1.5, 0, -2, 1001):
        with pytest.raises(ValueError, match="expected_steps"):
            estimate_run_cost_usd("deterministic_pipeline", expected_steps=bad_steps)  # type: ignore[arg-type]

    for bad_mult in (True, False, "1.5", 0.0, -1.0, float("nan"), float("inf"), 101.0):
        with pytest.raises(ValueError, match="side_effect_guard_multiplier"):
            estimate_run_latency_ms(
                "deterministic_pipeline",
                side_effect_guard_multiplier=bad_mult,  # type: ignore[arg-type]
            )

    decision = ArchitectureDecision(
        workflow_name="test_wf",
        recommended="deterministic_pipeline",
        feasible=True,
        estimated_cost_usd=0.0005,
        estimated_latency_ms=120.0,
        reasons=["Reason A", "Reason A"],
        trade_offs=["Trade-off A", "Trade-off A"],
    )
    assert decision.reasons == ["Reason A"]
    assert decision.trade_offs == ["Trade-off A"]

    with pytest.raises(ValidationError):
        ArchitectureDecision(
            workflow_name="test_wf",
            recommended="infeasible",
            feasible=True,
            estimated_cost_usd=0.0,
            estimated_latency_ms=0.0,
            reasons=["Reason A"],
            trade_offs=["Trade-off A"],
        )
