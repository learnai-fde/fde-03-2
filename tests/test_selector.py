def test_evaluates_lower_step_bounded_graph_fallback_and_downgrades() -> None:
    # 4-step bounded graph costs 0.048 and takes 2150 ms; 2-step bounded graph costs 0.024 and takes 1650 ms.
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
