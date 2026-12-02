"""Unit and integration tests for Lab 03 (Cross-Platform SysID & K1 ONNX RL)."""

from __future__ import annotations

import mujoco
import numpy as np

from lab02_ai_sapiens.config import PushScenario
from lab02_ai_sapiens.scene import build_k1_model
from lab03_sim2real_sysid.cli import run_lab03_preflight
from lab03_sim2real_sysid.config import SysIdOverride
from lab03_sim2real_sysid.onnx_policy import K1OnnxWalkController, projected_gravity_from_quat_wxyz
from lab03_sim2real_sysid.rl_vs_model import build_rl_viability_scenarios, run_k1_unified_episode
from lab03_sim2real_sysid.sysid_runners import (
    K1_FOOT_AND_FLOOR_GEOMS,
    apply_k1_true_friction,
    build_sysid_sweep_cases,
    run_cross_platform_sysid_study,
)
from sim2real_core.crn import compare_paired_results, derive_crn_rng


def test_lab03_projected_gravity_identity() -> None:
    pg = projected_gravity_from_quat_wxyz(np.array([1.0, 0.0, 0.0, 0.0]))
    assert np.allclose(pg, [0.0, 0.0, -1.0], atol=1e-6)


def test_lab03_onnx_spec_and_determinism() -> None:
    ctrl = K1OnnxWalkController()
    assert ctrl.spec.obs_dim == 390
    assert ctrl.spec.act_dim == 23
    assert ctrl.spec.history_length == 5
    assert abs(ctrl.spec.step_dt - 0.02) < 1e-9

    _, h = derive_crn_rng("test_lab03", "det", 0)
    sc = PushScenario("det_J10", h, impulse_ns=10.0, floor_friction=0.65)
    r1, _ = run_k1_unified_episode("rl_walk_onnx", sc, delay_mode="position")
    r2, _ = run_k1_unified_episode("rl_walk_onnx", sc, delay_mode="position")
    assert r1.success == r2.success is True
    assert r1.peak_tilt_deg == r2.peak_tilt_deg
    assert r1.total_thermal_i2t == r2.total_thermal_i2t


def test_lab03_true_friction_updates_floor_and_feet() -> None:
    model = build_k1_model()
    updated = apply_k1_true_friction(model, 0.25)
    assert set(updated) == set(K1_FOOT_AND_FLOOR_GEOMS)
    for gname in K1_FOOT_AND_FLOOR_GEOMS:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        assert abs(float(model.geom_friction[gid, 0]) - 0.25) < 1e-9


def test_lab03_preflight_passes() -> None:
    pf = run_lab03_preflight()
    assert pf["passed"], f"Preflight failed: {pf}"


def test_lab03_sysid_axes_complete() -> None:
    base, cases = build_sysid_sweep_cases()
    assert base.axis == "baseline"
    axes = {c.axis for c in cases}
    expected = {
        "solver_cone",
        "solver_impratio",
        "solver_noslip",
        "solver_timestep",
        "control_delay_ms",
        "friction_scale",
        "mass_inertia_scale",
        "actuator_gain_scale",
    }
    assert axes == expected


def test_lab03_paired_crn_rl_vs_dcm_smoke() -> None:
    # 6-pair smoke subset spanning easy to hard impulses
    scenarios = build_rl_viability_scenarios(impulses_ns=(6.0, 14.0, 22.0), frictions=(0.40, 0.80), master_seed=42)
    dcm_res = [run_k1_unified_episode("v1_dcm_balance", sc, delay_mode="torque")[0] for sc in scenarios]
    rl_res = [run_k1_unified_episode("rl_walk_onnx", sc, delay_mode="position")[0] for sc in scenarios]
    verdict = compare_paired_results(dcm_res, rl_res, alpha=0.025, min_discordant=4)
    assert verdict.total_pairs == 6
    assert verdict.candidate_successes >= verdict.baseline_successes
    assert not verdict.safety_regression


def test_lab03_cross_platform_sysid_smoke() -> None:
    out = run_cross_platform_sysid_study(episodes_per_case=1, master_seed=42)
    assert len(out["tornado_ranking"]) == 8
    assert len(out["ffw_cases"]) == 16
    assert len(out["k1_cases"]) == 16
