import pytest

from app.mcp.server import (
    assess_decision,
    audit_algorithm,
    monitor_asset,
    simulate_future,
)


def test_simulate_future_is_deterministic_and_traced():
    result = simulate_future(
        baseline={"index": 100.0},
        scenarios=[{"name": "base", "growth_rates": {"index": 0.1}}],
        horizon=2,
        step=1,
    )
    assert result["operation"] == "simulate_future"
    assert result["data"]["scenarios"][0]["series"][-1]["values"]["index"] == 121.0
    assert len(result["trace_id"]) == 64


def test_simulate_future_rejects_invalid_numbers():
    with pytest.raises(ValueError):
        simulate_future({"index": float("nan")}, [], horizon=2)
    with pytest.raises(ValueError):
        simulate_future({"index": 1.0}, [], horizon=2, step=3)


def test_audit_algorithm_rejects_group_length_mismatch():
    with pytest.raises(ValueError):
        audit_algorithm(
            "demo",
            [{"x": 1}, {"x": 2}],
            [0.1, 0.2],
            protected_attributes={"group": ["a"]},
        )


def test_monitor_asset_flags_threshold_breach():
    result = monitor_asset(
        "pump-1",
        {"temperature": 95.0},
        {"temperature": {"critical_high": 90.0}},
    )
    assert result["data"]["overall_status"] == "critical"


def test_assess_decision_requires_complete_scores():
    with pytest.raises(ValueError):
        assess_decision(
            "choose",
            [{"name": "cost", "weight": 1}],
            [{"name": "option-a", "scores": {}}],
        )
