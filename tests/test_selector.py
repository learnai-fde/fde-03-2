"""Tests for workflow architecture selection and cost estimation."""

import pytest
from pydantic import ValidationError

from fde_03_2.schemas import WorkflowProfile
from fde_03_2.selector import estimate_run_cost_usd, recommend_architecture


def test_prefers_deterministic_pipeline_when_steps_are_known() -> None:
    profile = WorkflowProfile(
        workflow_name="shipment_status_lookup",
        steps_known_in_advance=True,
        has_fixed_categories=False,
        requires_dynamic_exploration=False,
        max_budget_usd_per_run=0.10,
        max_latency_ms=1000.0,
    )
    decision = recommend_architecture(profile)
    assert decision.recommended == "deterministic_pipeline"
    assert decision.estimated_cost_usd == 0.0005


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
    assert decision.estimated_cost_usd == 0.002


def test_avoids_open_ended_agent_on_side_effects_or_tight_budget() -> None:
    side_effect_profile = WorkflowProfile(
        workflow_name="carrier_dispatch_update",
        steps_known_in_advance=False,
        has_fixed_categories=False,
        requires_dynamic_exploration=True,
        has_external_side_effects=True,
        max_budget_usd_per_run=0.50,
        max_latency_ms=5000.0,
    )
    decision = recommend_architecture(side_effect_profile)
    assert decision.recommended == "bounded_graph"

    tight_budget_profile = WorkflowProfile(
        workflow_name="exception_triage",
        steps_known_in_advance=False,
        has_fixed_categories=True,
        requires_dynamic_exploration=True,
        max_budget_usd_per_run=0.01,
        max_latency_ms=3000.0,
    )
    budget_decision = recommend_architecture(tight_budget_profile)
    assert budget_decision.recommended == "classifier_plus_template"


def test_allows_open_ended_agent_when_exploration_and_budget_fit() -> None:
    profile = WorkflowProfile(
        workflow_name="root_cause_investigation",
        steps_known_in_advance=False,
        has_fixed_categories=False,
        requires_dynamic_exploration=True,
        has_external_side_effects=False,
        max_budget_usd_per_run=0.50,
        max_latency_ms=8000.0,
    )
    decision = recommend_architecture(profile)
    assert decision.recommended == "open_ended_agent"
    assert decision.estimated_cost_usd == pytest.approx(0.27)


def test_rejects_invalid_profile_and_cost_inputs() -> None:
    with pytest.raises(ValidationError):
        WorkflowProfile(
            workflow_name="",
            steps_known_in_advance=True,
            has_fixed_categories=False,
            requires_dynamic_exploration=False,
            max_budget_usd_per_run=0.0,
            max_latency_ms=1000.0,
        )

    with pytest.raises(ValueError, match="expected_steps"):
        estimate_run_cost_usd("deterministic_pipeline", expected_steps=0)
