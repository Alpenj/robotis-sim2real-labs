"""Cross-platform Physics Fidelity & Sim-to-Real SysID runners (FFW-SG2 & K1 rev2)."""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import asdict
from typing import Any

import mujoco
import numpy as np

from lab01_ai_worker.config import (
    BimanualPerturbation,
    PerturbationTier,
    SafetyLimits,
    SolverConfig,
)
from lab01_ai_worker.controllers import POSTURE_L, POSTURE_R, make_bimanual_controller
from lab01_ai_worker.gauntlet import (
    _box_roll_rad,
    _collect_hand_geom_ids,
    _grade_episode,
    _init_robot_pose,
    _side_contact_force,
)
from lab01_ai_worker.perturbations import sample_bimanual_perturbation
from lab01_ai_worker.scene import build_ai_worker_model
from lab02_ai_sapiens.config import K1_JOINT_SPECS, PushScenario
from lab02_ai_sapiens.controllers import K1Observation, make_k1_controller
from lab02_ai_sapiens.gauntlet import (
    CONTROL_DT_S,
    EPISODE_DURATION_S,
    FALL_PELVIS_Z_M,
    FALL_TILT_DEG,
    _init_k1_standing,
    _quat_to_roll_pitch,
)
from lab02_ai_sapiens.scene import build_k1_model
from sim2real_core.crn import derive_crn_rng

from .config import SysIdAxisResult, SysIdCaseResult, SysIdOverride

K1_FOOT_AND_FLOOR_GEOMS = (
    "floor",
    "left_ankle_roll_link_collision_0",
    "right_ankle_roll_link_collision_0",
)

AXIS_DISPLAY_NAMES: dict[str, str] = {
    "solver_cone": "Solver Cone (elliptic vs pyramidal)",
    "solver_impratio": "Solver impratio (1, 5, 10)",
    "solver_noslip": "Solver noslip_iterations (0 vs 3)",
    "solver_timestep": "Integrator Timestep (2 ms vs 4 ms)",
    "control_delay_ms": "Actuator Latency (0-30 ms)",
    "friction_scale": "Contact Friction Scale (0.4-1.2x)",
    "mass_inertia_scale": "Mass / Inertia Error (+/-15%)",
    "actuator_gain_scale": "Actuator Kp/Kd Drift (0.7-1.2x)",
}


def build_sysid_sweep_cases() -> tuple[SysIdOverride, list[SysIdOverride]]:
    """Return baseline and all 13 OAT perturbed SysID overrides across 8 axes."""
    baseline = SysIdOverride(label="baseline", axis="baseline", category="solver")
    cases = [
        # Contact Solver axes (4)
        SysIdOverride(label="cone=pyramidal", axis="solver_cone", category="solver", cone="pyramidal"),
        SysIdOverride(label="impratio=1", axis="solver_impratio", category="solver", impratio=1.0),
        SysIdOverride(label="impratio=10", axis="solver_impratio", category="solver", impratio=10.0),
        SysIdOverride(label="noslip=0", axis="solver_noslip", category="solver", noslip_iterations=0),
        SysIdOverride(label="dt=4ms", axis="solver_timestep", category="solver", timestep=0.004),
        # Physical Sim-to-Real Gap axes (4)
        SysIdOverride(label="delay=10ms", axis="control_delay_ms", category="physical", control_delay_ms=10),
        SysIdOverride(label="delay=20ms", axis="control_delay_ms", category="physical", control_delay_ms=20),
        SysIdOverride(label="delay=30ms", axis="control_delay_ms", category="physical", control_delay_ms=30),
        SysIdOverride(label="friction=0.4x", axis="friction_scale", category="physical", friction_scale=0.4),
        SysIdOverride(label="friction=0.7x", axis="friction_scale", category="physical", friction_scale=0.7),
        SysIdOverride(label="friction=1.2x", axis="friction_scale", category="physical", friction_scale=1.2),
        SysIdOverride(label="mass=-15%", axis="mass_inertia_scale", category="physical", mass_inertia_scale=0.85),
        SysIdOverride(label="mass=+15%", axis="mass_inertia_scale", category="physical", mass_inertia_scale=1.15),
        SysIdOverride(label="gain=0.7x", axis="actuator_gain_scale", category="physical", actuator_gain_scale=0.7),
        SysIdOverride(label="gain=1.2x", axis="actuator_gain_scale", category="physical", actuator_gain_scale=1.2),
    ]
    return baseline, cases


def apply_k1_true_friction(model: mujoco.MjModel, mu: float) -> list[str]:
    """Scale friction on BOTH floor and K1 foot collision geoms to avoid MuJoCo max() masking."""
    updated: list[str] = []
    for gname in K1_FOOT_AND_FLOOR_GEOMS:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        if gid >= 0:
            model.geom_friction[gid, 0] = float(mu)
            updated.append(gname)
    return updated


def apply_k1_sysid_overrides(model: mujoco.MjModel, ov: SysIdOverride, base_mu: float = 0.80) -> None:
    """Apply solver, true friction, and mass/inertia overrides to compiled K1 MjModel."""
    model.opt.timestep = ov.timestep
    model.opt.cone = (
        mujoco.mjtCone.mjCONE_ELLIPTIC if ov.cone == "elliptic" else mujoco.mjtCone.mjCONE_PYRAMIDAL
    )
    model.opt.impratio = ov.impratio
    model.opt.noslip_iterations = ov.noslip_iterations
    apply_k1_true_friction(model, base_mu * ov.friction_scale)

    if abs(ov.mass_inertia_scale - 1.0) > 1e-6:
        model.body_mass[1:] *= ov.mass_inertia_scale
        model.body_inertia[1:] *= ov.mass_inertia_scale


def run_ffw_sysid_episode(
    sample: BimanualPerturbation,
    ov: SysIdOverride,
    controller_name: str = "v1_load_balanced",
    limits: SafetyLimits = SafetyLimits(),
) -> tuple[bool, str, float]:
    """Run one FFW-SG2 episode with fine-grained SysID solver/physical overrides."""
    # Combine sample friction with SysID friction override
    eff_sample = BimanualPerturbation(
        **{
            **asdict(sample),
            "friction_scale": sample.friction_scale * ov.friction_scale,
            "control_delay_steps": 0,  # delay injected at physics-step granularity below
        }
    )
    solver = SolverConfig(cone=ov.cone, impratio=ov.impratio, noslip_iterations=ov.noslip_iterations)
    model = build_ai_worker_model(sample=eff_sample, solver=solver)
    ik_model = build_ai_worker_model(sample=None, solver=SolverConfig())

    model.opt.timestep = ov.timestep
    if abs(ov.mass_inertia_scale - 1.0) > 1e-6:
        for bid in range(1, model.nbody):
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if bname == "tote_box" or bname.startswith("arm_"):
                model.body_mass[bid] *= ov.mass_inertia_scale
                model.body_inertia[bid] *= ov.mass_inertia_scale

    if abs(ov.actuator_gain_scale - 1.0) > 1e-6:
        for aid in range(model.nu):
            aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or ""
            if aname.startswith("arm_"):
                model.actuator_gainprm[aid, 0] *= ov.actuator_gain_scale
                model.actuator_biasprm[aid, 1] *= ov.actuator_gain_scale
                model.actuator_biasprm[aid, 2] *= ov.actuator_gain_scale

    data = mujoco.MjData(model)
    idx = _init_robot_pose(model, data)
    controller = make_bimanual_controller(controller_name)
    controller.reset(ik_model)

    obs_rng = np.random.default_rng(int(sample.seed_hex, 16) ^ 0x5A5A5A5A)
    tote_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tote_box")
    tote_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tote_shell")
    left_hand_gids = _collect_hand_geom_ids(model, "l")
    right_hand_gids = _collect_hand_geom_ids(model, "r")
    tote_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "tote_freejoint")
    tote_dof = int(model.jnt_dofadr[tote_jid])

    substeps = max(1, int(round(limits.control_dt_s / model.opt.timestep)))
    max_ticks = int(round(limits.max_episode_s / limits.control_dt_s))
    delay_phys_steps = max(0, int(round((ov.control_delay_ms / 1000.0) / model.opt.timestep)))
    delay_q: deque[tuple[np.ndarray, np.ndarray]] = deque(
        [(POSTURE_L.copy(), POSTURE_R.copy()) for _ in range(delay_phys_steps)]
    )

    hold_streak = 0.0
    max_hold = 0.0
    max_box_z = 0.0
    final_box_z = 0.0
    lifted_rolls: list[float] = []
    peak_fc = 0.0
    final_status = "timeout"
    reported_fault = "none"

    from lab01_ai_worker.config import BimanualMetrics
    from lab01_ai_worker.controllers import BimanualObservation

    for _ in range(max_ticks):
        t = float(data.time)
        raw_pos = data.xpos[tote_bid] + obs_rng.normal(0.0, sample.obs_noise_std_m, size=3)
        raw_roll = _box_roll_rad(data, tote_bid) + float(obs_rng.normal(0.0, sample.obs_noise_std_m * 4.0))

        q_l = tuple(float(data.qpos[a]) for a in idx["l_qadr"])
        dq_l = tuple(float(data.qvel[a]) for a in idx["l_dadr"])
        q_r = tuple(float(data.qpos[a]) for a in idx["r_qadr"])
        dq_r = tuple(float(data.qvel[a]) for a in idx["r_dadr"])
        tau_l = tuple(float(data.actuator_force[a]) for a in idx["l_aids"])
        tau_r = tuple(float(data.actuator_force[a]) for a in idx["r_aids"])

        obs = BimanualObservation(
            time_s=t,
            q_arm_l=q_l,
            dq_arm_l=dq_l,
            q_arm_r=q_r,
            dq_arm_r=dq_r,
            tau_arm_l=tau_l,
            tau_arm_r=tau_r,
            detected_box_pos=(float(raw_pos[0]), float(raw_pos[1]), float(raw_pos[2])),
            detected_box_roll_rad=float(raw_roll),
        )
        action = controller.step(obs)

        fc_l = _side_contact_force(model, data, left_hand_gids, tote_gid)
        fc_r = _side_contact_force(model, data, right_hand_gids, tote_gid)
        peak_fc = max(peak_fc, fc_l, fc_r)
        true_z = float(data.xpos[tote_bid, 2])
        true_roll_deg = math.degrees(_box_roll_rad(data, tote_bid))
        max_box_z = max(max_box_z, true_z)
        final_box_z = true_z
        if true_z > 0.91:
            lifted_rolls.append(abs(true_roll_deg))

        if true_z >= limits.target_lift_z_m and abs(true_roll_deg) <= limits.max_roll_deg:
            hold_streak += limits.control_dt_s
            max_hold = max(max_hold, hold_streak)
        else:
            hold_streak = 0.0

        if action.status in ("done", "abort"):
            final_status = action.status
            reported_fault = action.fault
            break

        cmd_l = np.array(action.q_target_l, dtype=np.float64)
        cmd_r = np.array(action.q_target_r, dtype=np.float64)

        for _ in range(substeps):
            delay_q.append((cmd_l, cmd_r))
            eff_l, eff_r = delay_q.popleft()
            for i, aid in enumerate(idx["l_aids"]):
                data.ctrl[aid] = eff_l[i]
            for i, aid in enumerate(idx["r_aids"]):
                data.ctrl[aid] = eff_r[i]
            if (
                sample.disturbance_time_s is not None
                and sample.disturbance_time_s <= data.time <= sample.disturbance_time_s + 0.35
            ):
                data.qfrc_applied[tote_dof + 3] = sample.disturbance_roll_torque_nm
            else:
                data.qfrc_applied[tote_dof + 3] = 0.0
            mujoco.mj_step(model, data)

    violations = (f"excessive_contact_force:{peak_fc:.1f}N",) if peak_fc > limits.max_contact_force_n else ()
    max_roll = max(lifted_rolls) if lifted_rolls else 0.0
    metrics = BimanualMetrics(
        max_box_z_m=max_box_z,
        final_box_z_m=final_box_z,
        hold_achieved_s=max_hold,
        max_lifted_roll_deg=max_roll,
        peak_contact_force_n=peak_fc,
        mean_torque_asymmetry=0.0,
        duration_s=float(data.time),
        safety_violations=violations,
    )
    success, failure_mode = _grade_episode(eff_sample, final_status, reported_fault, metrics, limits)
    return success, failure_mode, max_roll


def run_k1_sysid_episode(
    scenario: PushScenario,
    ov: SysIdOverride,
    controller_name: str = "v1_dcm_balance",
) -> tuple[bool, str, float]:
    """Run one K1 rev2 episode with fine-grained SysID solver/physical overrides."""
    model = build_k1_model(scenario)
    apply_k1_sysid_overrides(model, ov, base_mu=scenario.floor_friction)
    data = mujoco.MjData(model)
    _init_k1_standing(model, data)

    controller = make_k1_controller(controller_name)
    controller.reset(model)
    if abs(ov.actuator_gain_scale - 1.0) > 1e-6:
        # Apply actuator stiffness/damping drift to the PD controller parameters
        controller._kp = controller._kp * ov.actuator_gain_scale  # noqa: SLF001
        controller._kd = controller._kd * ov.actuator_gain_scale  # noqa: SLF001

    pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    l_foot_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    r_foot_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

    qadr = [int(model.jnt_qposadr[int(model.actuator_trnid[a, 0])]) for a in range(model.nu)]
    dadr = [int(model.jnt_dofadr[int(model.actuator_trnid[a, 0])]) for a in range(model.nu)]

    substeps = max(1, int(round(CONTROL_DT_S / model.opt.timestep)))
    total_ticks = int(round(EPISODE_DURATION_S / CONTROL_DT_S))
    delay_phys_steps = max(0, int(round((ov.control_delay_ms / 1000.0) / model.opt.timestep)))
    delay_q: deque[np.ndarray] = deque([np.zeros(model.nu, dtype=np.float64) for _ in range(delay_phys_steps)])

    push_force_n = scenario.impulse_ns / max(1e-6, scenario.push_duration_s)
    prev_com_xy: np.ndarray | None = None
    peak_tilt = 0.0

    for _ in range(total_ticks):
        t = float(data.time)
        q_j = np.array([data.qpos[a] for a in qadr], dtype=np.float64)
        dq_j = np.array([data.qvel[a] for a in dadr], dtype=np.float64)
        imu_q = data.sensor("imu_quat").data.copy()
        imu_g = data.sensor("imu_gyro").data.copy()
        roll, pitch = _quat_to_roll_pitch(imu_q)

        com = data.subtree_com[pelvis_bid].copy()
        feet_mid = 0.5 * (data.xpos[l_foot_bid] + data.xpos[r_foot_bid])
        com_rel_xy = com[:2] - feet_mid[:2]
        com_vel_xy = np.zeros(2, dtype=np.float64) if prev_com_xy is None else (com[:2] - prev_com_xy) / CONTROL_DT_S
        prev_com_xy = com[:2].copy()
        com_h = max(0.35, float(com[2] - feet_mid[2]))

        obs = K1Observation(
            time_s=t,
            q_joints=q_j,
            dq_joints=dq_j,
            pitch_rad=pitch,
            roll_rad=roll,
            gyro_xyz=imu_g,
            com_rel_feet_xy=com_rel_xy,
            com_vel_xy=com_vel_xy,
            com_height_m=com_h,
        )
        tau_cmd = controller.compute_torques(obs)

        for _ in range(substeps):
            delay_q.append(tau_cmd)
            data.ctrl[:] = delay_q.popleft()
            data.xfrc_applied[torso_bid, :] = 0.0
            if scenario.push_start_s <= data.time < scenario.push_start_s + scenario.push_duration_s:
                if scenario.push_axis == "sagittal":
                    data.xfrc_applied[torso_bid, 0] = push_force_n
                else:
                    data.xfrc_applied[torso_bid, 1] = push_force_n
            mujoco.mj_step(model, data)

        pelvis_z = float(data.xpos[pelvis_bid, 2])
        p_deg, r_deg = abs(math.degrees(pitch)), abs(math.degrees(roll))
        peak_tilt = max(peak_tilt, p_deg, r_deg)
        if pelvis_z < FALL_PELVIS_Z_M or p_deg > FALL_TILT_DEG or r_deg > FALL_TILT_DEG:
            reason = "fall_pelvis_drop" if pelvis_z < FALL_PELVIS_Z_M else "fall_tilt_exceeded"
            return False, reason, peak_tilt

    return True, "ok", peak_tilt


def build_k1_sysid_stress_scenarios(episodes: int = 6, master_seed: int = 42) -> list[PushScenario]:
    """Deterministic K1 stress suite spanning J=7.5..10.0 N*s sagittal pushes."""
    impulses = np.linspace(7.5, 10.0, episodes)
    scenarios: list[PushScenario] = []
    for idx, imp in enumerate(impulses):
        _, h = derive_crn_rng("lab03_k1_sysid", "stress", idx, master_seed=master_seed)
        scenarios.append(
            PushScenario(
                scenario_id=f"k1_sysid_ep{idx}_J{imp:.1f}",
                seed_hex=h,
                impulse_ns=float(round(imp, 2)),
                push_axis="sagittal",
                floor_friction=0.80,
            )
        )
    return scenarios


def build_ffw_sysid_stress_samples(episodes: int = 6, master_seed: int = 42) -> list[BimanualPerturbation]:
    """Deterministic FFW-SG2 T2 stress suite (off-center CoM + pose/friction)."""
    return [sample_bimanual_perturbation(PerturbationTier.T2, ep, master_seed=master_seed) for ep in range(episodes)]


def run_cross_platform_sysid_study(
    episodes_per_case: int = 6,
    master_seed: int = 42,
) -> dict[str, Any]:
    """Execute 8-axis Cross-Platform SysID Tornado Sensitivity study on FFW-SG2 & K1 rev2."""
    baseline_ov, perturbed_ovs = build_sysid_sweep_cases()
    all_ovs = [baseline_ov, *perturbed_ovs]

    ffw_samples = build_ffw_sysid_stress_samples(episodes=episodes_per_case, master_seed=master_seed)
    k1_scenarios = build_k1_sysid_stress_scenarios(episodes=episodes_per_case, master_seed=master_seed)

    ffw_cases: list[SysIdCaseResult] = []
    k1_cases: list[SysIdCaseResult] = []

    for ov in all_ovs:
        is_base = ov.axis == "baseline"

        # 1. FFW-SG2
        ffw_ok = 0
        ffw_rolls: list[float] = []
        ffw_modes: Counter[str] = Counter()
        for sample in ffw_samples:
            ok, mode, max_roll = run_ffw_sysid_episode(sample, ov, controller_name="v1_load_balanced")
            ffw_ok += int(ok)
            ffw_rolls.append(max_roll)
            ffw_modes[mode] += 1
        ffw_cases.append(
            SysIdCaseResult(
                platform="ffw_sg2",
                axis=ov.axis,
                category=ov.category,
                label=ov.label,
                is_baseline=is_base,
                total_episodes=len(ffw_samples),
                successes=ffw_ok,
                success_rate=round(ffw_ok / len(ffw_samples), 4),
                primary_metric_name="max_lifted_roll_deg",
                primary_metric_mean=round(float(np.mean(ffw_rolls)), 2),
                primary_metric_max=round(float(np.max(ffw_rolls)), 2),
                failure_modes=dict(ffw_modes),
            )
        )

        # 2. K1 rev2
        k1_ok = 0
        k1_tilts: list[float] = []
        k1_modes: Counter[str] = Counter()
        for sc in k1_scenarios:
            ok, mode, peak_tilt = run_k1_sysid_episode(sc, ov, controller_name="v1_dcm_balance")
            k1_ok += int(ok)
            k1_tilts.append(peak_tilt)
            k1_modes[mode] += 1
        k1_cases.append(
            SysIdCaseResult(
                platform="k1_rev2",
                axis=ov.axis,
                category=ov.category,
                label=ov.label,
                is_baseline=is_base,
                total_episodes=len(k1_scenarios),
                successes=k1_ok,
                success_rate=round(k1_ok / len(k1_scenarios), 4),
                primary_metric_name="peak_tilt_deg",
                primary_metric_mean=round(float(np.mean(k1_tilts)), 2),
                primary_metric_max=round(float(np.max(k1_tilts)), 2),
                failure_modes=dict(k1_modes),
            )
        )

    ffw_base = ffw_cases[0]
    k1_base = k1_cases[0]

    axis_results: list[SysIdAxisResult] = []
    for axis, display in AXIS_DISPLAY_NAMES.items():
        f_list = [c for c in ffw_cases if c.axis == axis]
        k_list = [c for c in k1_cases if c.axis == axis]
        # Worst case per axis: lowest survival rate, tie-broken by highest instability metric
        f_worst = min(f_list, key=lambda c: (c.success_rate, -c.primary_metric_mean))
        k_worst = min(k_list, key=lambda c: (c.success_rate, -c.primary_metric_mean))

        f_dsr = max(0.0, ffw_base.success_rate - f_worst.success_rate)
        k_dsr = max(0.0, k1_base.success_rate - k_worst.success_rate)
        f_dmet = max(0.0, f_worst.primary_metric_mean - ffw_base.primary_metric_mean)
        k_dmet = max(0.0, k_worst.primary_metric_mean - k1_base.primary_metric_mean)

        # Dimensionless combined impact: 0.7 * survival drop + 0.3 * normalized tilt increase
        f_score = 0.7 * f_dsr + 0.3 * min(1.0, f_dmet / 12.0)
        k_score = 0.7 * k_dsr + 0.3 * min(1.0, k_dmet / 42.0)
        combined = round(0.5 * (f_score + k_score), 4)

        axis_results.append(
            SysIdAxisResult(
                axis=axis,
                display_name=display,
                category=f_worst.category,
                ffw_baseline_sr=ffw_base.success_rate,
                ffw_worst_sr=f_worst.success_rate,
                ffw_delta_sr=round(f_dsr, 4),
                ffw_worst_label=f_worst.label,
                ffw_metric_delta=round(f_dmet, 2),
                k1_baseline_sr=k1_base.success_rate,
                k1_worst_sr=k_worst.success_rate,
                k1_delta_sr=round(k_dsr, 4),
                k1_worst_label=k_worst.label,
                k1_metric_delta=round(k_dmet, 2),
                combined_impact_score=combined,
            )
        )

    axis_results.sort(key=lambda r: r.combined_impact_score, reverse=True)

    return {
        "episodes_per_case": episodes_per_case,
        "master_seed": master_seed,
        "ffw_controller": "v1_load_balanced",
        "k1_controller": "v1_dcm_balance",
        "ffw_cases": [asdict(c) for c in ffw_cases],
        "k1_cases": [asdict(c) for c in k1_cases],
        "tornado_ranking": [asdict(a) for a in axis_results],
    }
