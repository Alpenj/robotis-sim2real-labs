"""Unit and integration tests for sim2real_core and Lab 01 (ROBOTIS AI Worker FFW-SG2)."""

from __future__ import annotations

import gc
import weakref
from dataclasses import dataclass

import mujoco
import pytest

from lab01_ai_worker import gauntlet
from lab01_ai_worker.config import BimanualPerturbation, PerturbationTier, SafetyLimits, SolverConfig
from lab01_ai_worker.controllers import BimanualAction, BimanualObservation, make_bimanual_controller
from lab01_ai_worker.gauntlet import run_bimanual_episode, run_bimanual_suite, run_preflight
from lab01_ai_worker.perturbations import sample_bimanual_perturbation
from sim2real_core.crn import derive_crn_rng


@dataclass(frozen=True)
class ModelBuild:
    """One observed scene build; the weak reference keeps the ~100 MiB model collectable."""

    sample: BimanualPerturbation | None
    solver: SolverConfig
    model_ref: weakref.ref[mujoco.MjModel]
    reused: bool


@pytest.fixture
def model_builds(monkeypatch: pytest.MonkeyPatch) -> list[ModelBuild]:
    """Record every scene the gauntlet builds while keeping the real builder."""
    builds: list[ModelBuild] = []
    real_build = gauntlet.build_ai_worker_model

    def recording_build(
        sample: BimanualPerturbation | None = None, solver: SolverConfig = SolverConfig()
    ) -> mujoco.MjModel:
        model = real_build(sample=sample, solver=solver)
        # A model handed out twice must still be alive, whereas a bare id() may be recycled.
        reused = any(build.model_ref() is model for build in builds)
        builds.append(ModelBuild(sample, solver, weakref.ref(model), reused))
        return model

    monkeypatch.setattr(gauntlet, "build_ai_worker_model", recording_build)
    return builds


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


def test_lab01_empty_suite_builds_no_models(model_builds: list[ModelBuild]) -> None:
    assert run_bimanual_suite("v1_load_balanced", episodes_per_tier=0) == []
    assert model_builds == []


def test_lab01_suite_builds_nominal_ik_model_once_per_call(model_builds: list[ModelBuild]) -> None:
    # Long enough for T2 and T3 to squeeze the tote, so contact dynamics enter the compared metrics.
    # 25 Hz control halves the IK work without changing what the comparison covers.
    limits = SafetyLimits(max_episode_s=1.9, control_dt_s=0.04)
    samples = [sample_bimanual_perturbation(tier, 0, master_seed=42) for tier in PerturbationTier]

    first = run_bimanual_suite("v1_load_balanced", episodes_per_tier=1, limits=limits)
    first_count = len(model_builds)
    second = run_bimanual_suite("v1_load_balanced", episodes_per_tier=1, limits=limits)
    suite_count = len(model_builds)
    standalone = [
        run_bimanual_episode(make_bimanual_controller("v1_load_balanced"), sample, limits=limits)[0]
        for sample in samples
    ]

    for builds in (model_builds[:first_count], model_builds[first_count:suite_count]):
        assert [build.sample for build in builds if build.sample is not None] == samples
        assert sum(build.sample is None for build in builds) == 1
    assert sum(build.sample is None for build in model_builds[suite_count:]) == len(samples)
    assert all(build.solver == SolverConfig() for build in model_builds)

    # No call hands out an earlier model, and none outlives the call that built it.
    assert not any(build.reused for build in model_builds)
    gc.collect()
    assert all(build.model_ref() is None for build in model_builds)

    assert first == second == standalone
    contact_tiers = {result.sample.tier for result in first if result.metrics.peak_contact_force_n > 1.0}
    assert contact_tiers >= {PerturbationTier.T2, PerturbationTier.T3}


class _OneStepController:
    """Custom controller that keeps its IK model and finishes on the first tick."""

    name = "one_step"
    ik_model: mujoco.MjModel

    def reset(self, ik_model: mujoco.MjModel) -> None:
        self.ik_model = ik_model

    def step(self, obs: BimanualObservation) -> BimanualAction:
        return BimanualAction(obs.q_arm_l, obs.q_arm_r, phase="hold", status="done")


def test_lab01_custom_controller_episode_uses_its_solver_for_both_models(model_builds: list[ModelBuild]) -> None:
    sample = sample_bimanual_perturbation(PerturbationTier.T0, 0, master_seed=42)
    solver = SolverConfig(cone="pyramidal", impratio=1.0, noslip_iterations=0)
    controller = _OneStepController()
    result, steps, _ = run_bimanual_episode(controller, sample, solver=solver)

    assert (result.controller_name, result.status, len(steps)) == ("one_step", "done", 1)
    assert sorted(build.sample is None for build in model_builds) == [False, True]
    assert all(build.solver is solver and not build.reused for build in model_builds)
    nominal = next(build for build in model_builds if build.sample is None)
    assert nominal.model_ref() is controller.ik_model
    option = controller.ik_model.opt
    assert option.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
    assert (option.impratio, option.noslip_iterations) == (1.0, 0)
