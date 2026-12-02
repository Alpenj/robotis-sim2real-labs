"""Unit and integration tests for Lab 02 (ROBOTIS AI SAPIENS K1 rev2)."""

from __future__ import annotations

from lab02_ai_sapiens.config import PushScenario
from lab02_ai_sapiens.controllers import make_k1_controller
from lab02_ai_sapiens.gauntlet import (
    build_viability_grid_scenarios,
    run_k1_episode,
    run_k1_preflight,
)


def test_k1_preflight_passes() -> None:
    audit = run_k1_preflight()
    assert audit.passed is True
    assert all(c["passed"] for c in audit.checks)


def test_k1_viability_grid_determinism() -> None:
    g1 = build_viability_grid_scenarios(master_seed=42)
    g2 = build_viability_grid_scenarios(master_seed=42)
    assert g1 == g2
    assert len(g1) == 25


def test_k1_dcm_controller_thermal_metrics() -> None:
    sc = PushScenario("test_push", "0123456789abcdef", impulse_ns=10.0, floor_friction=0.80)
    res, steps, _ = run_k1_episode(make_k1_controller("v1_dcm_balance"), sc)
    assert len(steps) > 20
    assert res.metrics.total_thermal_i2t > 0.0
    assert res.success is True
