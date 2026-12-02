"""Unit and integration tests for sim2real_core and Lab 01 (ROBOTIS AI Worker FFW-SG2)."""

from __future__ import annotations

from lab01_ai_worker.config import PerturbationTier
from lab01_ai_worker.controllers import make_bimanual_controller
from lab01_ai_worker.gauntlet import run_bimanual_episode, run_preflight
from lab01_ai_worker.perturbations import sample_bimanual_perturbation
from sim2real_core.crn import derive_crn_rng


def test_crn_determinism() -> None:
    _, h1 = derive_crn_rng("lab01", "T2", 3, 42)
    _, h2 = derive_crn_rng("lab01", "T2", 3, 42)
    assert h1 == h2

    s1 = sample_bimanual_perturbation(PerturbationTier.T2, 1, master_seed=42)
    s2 = sample_bimanual_perturbation(PerturbationTier.T2, 1, master_seed=42)
    assert s1 == s2


def test_lab01_preflight_passes() -> None:
    audit = run_preflight()
    assert audit.passed is True
    assert all(c["passed"] for c in audit.checks)


def test_lab01_t0_nominal_lift() -> None:
    sample = sample_bimanual_perturbation(PerturbationTier.T0, 0, master_seed=42)
    for cname in ("v0_symmetric", "v1_load_balanced", "v2_fault_aware"):
        res, steps, _ = run_bimanual_episode(make_bimanual_controller(cname), sample)
        assert len(steps) > 20
        assert res.metrics.max_box_z_m > 0.96, f"{cname} failed nominal lift: {res}"


def test_lab01_t4_fault_detection() -> None:
    for ep_idx, expected in ((0, "vision_freeze"), (2, "arm_l_stall")):
        sample = sample_bimanual_perturbation(PerturbationTier.T4, ep_idx, master_seed=42)
        assert sample.fault_type == expected
        res, _, _ = run_bimanual_episode(make_bimanual_controller("v2_fault_aware"), sample)
        assert res.status == "abort"
        assert res.reported_fault == expected
        assert res.success is True
