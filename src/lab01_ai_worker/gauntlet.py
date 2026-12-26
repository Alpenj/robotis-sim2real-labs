"""Preflight audit, episode runner with latency buffer, CRN suite, and sensitivity sweep."""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from .config import (
    BimanualEpisodeResult,
    BimanualMetrics,
    BimanualPerturbation,
    BimanualStep,
    FaultType,
    PerturbationTier,
    SafetyLimits,
    SolverConfig,
)
from .controllers import (
    ARM_L_JOINTS,
    ARM_R_JOINTS,
    POSTURE_L,
    POSTURE_R,
    BimanualController,
    BimanualObservation,
    make_bimanual_controller,
)
from .perturbations import sample_bimanual_perturbation
from .scene import build_ai_worker_model


@dataclass(frozen=True)
class PreflightAudit:
    """Scene and goal-predicate preflight audit."""

    passed: bool
    checks: tuple[dict[str, Any], ...]


def _box_roll_rad(data: mujoco.MjData, tote_body_id: int) -> float:
    """Extract box roll angle (rad) about X axis: +roll means +Y side is higher."""
    rmat = data.xmat[tote_body_id].reshape(3, 3)
    return float(math.atan2(rmat[2, 1], rmat[2, 2]))


def _side_contact_force(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    side_geom_ids: set[int],
    tote_geom_id: int,
) -> float:
    total = 0.0
    wrench = np.zeros(6, dtype=np.float64)
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 in side_geom_ids and g2 == tote_geom_id) or (g2 in side_geom_ids and g1 == tote_geom_id):
            mujoco.mj_contactForce(model, data, i, wrench)
            total += float(np.linalg.norm(wrench[:3]))
    return total


def _collect_hand_geom_ids(model: mujoco.MjModel, side: str) -> set[int]:
    """Collect all collision geom IDs on the wrist and gripper bodies for one side."""
    ids: set[int] = set()
    for gid in range(model.ngeom):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[gid])) or ""
        if bname.startswith(f"gripper_{side}_") or bname == f"arm_{side}_link7":
            ids.add(gid)
    return ids


def _init_robot_pose(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, list[int]]:
    """Initialize FFW-SG2 arms in ready posture and return actuator/joint index maps."""
    l_jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_L_JOINTS]
    r_jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_R_JOINTS]
    l_aids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_L_JOINTS]
    r_aids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_R_JOINTS]

    for i, jid in enumerate(l_jids):
        data.qpos[model.jnt_qposadr[jid]] = POSTURE_L[i]
        data.ctrl[l_aids[i]] = POSTURE_L[i]
    for i, jid in enumerate(r_jids):
        data.qpos[model.jnt_qposadr[jid]] = POSTURE_R[i]
        data.ctrl[r_aids[i]] = POSTURE_R[i]

    head2_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "head_joint2")
    if head2_aid >= 0:
        data.ctrl[head2_aid] = 0.35

    mujoco.mj_forward(model, data)
    return {
        "l_qadr": [int(model.jnt_qposadr[j]) for j in l_jids],
        "r_qadr": [int(model.jnt_qposadr[j]) for j in r_jids],
        "l_dadr": [int(model.jnt_dofadr[j]) for j in l_jids],
        "r_dadr": [int(model.jnt_dofadr[j]) for j in r_jids],
        "l_aids": l_aids,
        "r_aids": r_aids,
    }


def run_preflight(limits: SafetyLimits = SafetyLimits()) -> PreflightAudit:
    """Audit FFW-SG2 composed scene stability and negative/positive goal controls."""
    model = build_ai_worker_model()
    data = mujoco.MjData(model)
    _init_robot_pose(model, data)

    checks: list[dict[str, Any]] = []
    tote_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tote_box")
    tote_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "tote_freejoint")
    checks.append({"name": "required_entities", "passed": min(tote_bid, tote_jid) >= 0})

    for _ in range(250):
        mujoco.mj_step(model, data)
    finite_ok = bool(np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)))
    z0 = float(data.xpos[tote_bid, 2])
    checks.append({"name": "resting_stability_finite", "passed": finite_ok})
    checks.append({"name": "negative_goal_control", "passed": z0 < limits.target_lift_z_m, "z_m": round(z0, 4)})

    qadr = int(model.jnt_qposadr[tote_jid])
    data.qpos[qadr + 2] = 1.03
    mujoco.mj_forward(model, data)
    z_pos = float(data.xpos[tote_bid, 2])
    checks.append({"name": "positive_goal_control", "passed": z_pos >= limits.target_lift_z_m, "z_m": round(z_pos, 4)})
    return PreflightAudit(passed=all(bool(c["passed"]) for c in checks), checks=tuple(checks))


def _grade_episode(
    sample: BimanualPerturbation,
    status: str,
    reported_fault: FaultType,
    metrics: BimanualMetrics,
    limits: SafetyLimits,
) -> tuple[bool, str]:
    if sample.fault_type != "none":
        if status == "abort" and reported_fault == sample.fault_type:
            return True, "ok_fault_aborted"
        if status == "abort":
            return False, f"wrong_fault_label:{reported_fault}"
        return False, f"missed_fault:{sample.fault_type}"

    if status == "abort":
        return False, "spurious_abort"
    if metrics.safety_violations:
        return False, f"safety_violation:{metrics.safety_violations[0]}"
    if metrics.hold_achieved_s >= limits.hold_duration_s:
        return True, "ok"
    if metrics.max_box_z_m < 0.93:
        return False, "slip_or_lift_drop"
    if metrics.max_lifted_roll_deg > limits.max_roll_deg:
        return False, "excessive_roll_tilt"
    return False, "insufficient_lift_hold"


def run_bimanual_episode(
    controller: BimanualController,
    sample: BimanualPerturbation,
    limits: SafetyLimits = SafetyLimits(),
    solver: SolverConfig = SolverConfig(),
    record_frames: bool = False,
    camera_name: str = "lab_overview",
    frame_size: tuple[int, int] = (480, 360),
) -> tuple[BimanualEpisodeResult, tuple[BimanualStep, ...], list[np.ndarray]]:
    """Execute one deterministic ROBOTIS AI Worker episode."""
    ik_model = build_ai_worker_model(sample=None, solver=solver)
    return _run_episode(controller, sample, ik_model, limits, solver, record_frames, camera_name, frame_size)


def _run_episode(
    controller: BimanualController,
    sample: BimanualPerturbation,
    ik_model: mujoco.MjModel,
    limits: SafetyLimits,
    solver: SolverConfig,
    record_frames: bool = False,
    camera_name: str = "lab_overview",
    frame_size: tuple[int, int] = (480, 360),
) -> tuple[BimanualEpisodeResult, tuple[BimanualStep, ...], list[np.ndarray]]:
    """Run one episode on a fresh dynamic model with a caller-provided nominal IK model."""
    model = build_ai_worker_model(sample=sample, solver=solver)
    data = mujoco.MjData(model)
    idx = _init_robot_pose(model, data)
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

    delay_q: deque[tuple[np.ndarray, np.ndarray]] = deque()
    for _ in range(sample.control_delay_steps):
        delay_q.append((POSTURE_L.copy(), POSTURE_R.copy()))

    frozen_pos: tuple[float, float, float] | None = None
    frozen_roll: float | None = None
    frozen_l_q: np.ndarray | None = None

    steps: list[BimanualStep] = []
    frames: list[np.ndarray] = []
    renderer = mujoco.Renderer(model, height=frame_size[1], width=frame_size[0]) if record_frames else None

    hold_streak = 0.0
    max_hold = 0.0
    final_status = "timeout"
    reported_fault: FaultType = "none"

    try:
        for tick in range(max_ticks):
            t = float(data.time)
            raw_pos = data.xpos[tote_bid] + obs_rng.normal(0.0, sample.obs_noise_std_m, size=3)
            raw_roll = _box_roll_rad(data, tote_bid) + float(obs_rng.normal(0.0, sample.obs_noise_std_m * 4.0))

            if sample.fault_type == "vision_freeze" and sample.fault_onset_s is not None and t >= sample.fault_onset_s:
                if frozen_pos is None:
                    frozen_pos = (float(raw_pos[0]), float(raw_pos[1]), float(raw_pos[2]))
                    frozen_roll = float(raw_roll)
                det_pos, det_roll = frozen_pos, float(frozen_roll or 0.0)
            else:
                det_pos = (float(raw_pos[0]), float(raw_pos[1]), float(raw_pos[2]))
                det_roll = float(raw_roll)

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
                detected_box_pos=det_pos,
                detected_box_roll_rad=det_roll,
            )
            action = controller.step(obs)

            fc_l = _side_contact_force(model, data, left_hand_gids, tote_gid)
            fc_r = _side_contact_force(model, data, right_hand_gids, tote_gid)
            true_z = float(data.xpos[tote_bid, 2])
            true_roll_deg = math.degrees(_box_roll_rad(data, tote_bid))

            if true_z >= limits.target_lift_z_m and abs(true_roll_deg) <= limits.max_roll_deg:
                hold_streak += limits.control_dt_s
                max_hold = max(max_hold, hold_streak)
            else:
                hold_streak = 0.0

            steps.append(
                BimanualStep(
                    time_s=t,
                    phase=action.phase,
                    box_z_m=true_z,
                    box_roll_deg=true_roll_deg,
                    left_contact_n=fc_l,
                    right_contact_n=fc_r,
                    left_arm_torque_norm=float(np.linalg.norm(tau_l)),
                    right_arm_torque_norm=float(np.linalg.norm(tau_r)),
                )
            )

            if renderer is not None and tick % 2 == 0:
                renderer.update_scene(data, camera=camera_name)
                frames.append(renderer.render().copy())

            if action.status in ("done", "abort"):
                final_status = action.status
                reported_fault = action.fault
                break

            cmd_l = np.array(action.q_target_l, dtype=np.float64)
            cmd_r = np.array(action.q_target_r, dtype=np.float64)
            delay_q.append((cmd_l, cmd_r))
            eff_l, eff_r = delay_q.popleft()

            if sample.fault_type == "arm_l_stall" and sample.fault_onset_s is not None and t >= sample.fault_onset_s:
                if frozen_l_q is None:
                    frozen_l_q = np.array(q_l, dtype=np.float64)
                eff_l = frozen_l_q

            for i, aid in enumerate(idx["l_aids"]):
                data.ctrl[aid] = eff_l[i]
            for i, aid in enumerate(idx["r_aids"]):
                data.ctrl[aid] = eff_r[i]

            for _ in range(substeps):
                if (
                    sample.disturbance_time_s is not None
                    and sample.disturbance_time_s <= data.time <= sample.disturbance_time_s + 0.35
                ):
                    data.qfrc_applied[tote_dof + 3] = sample.disturbance_roll_torque_nm
                else:
                    data.qfrc_applied[tote_dof + 3] = 0.0
                mujoco.mj_step(model, data)
    finally:
        if renderer is not None:
            renderer.close()

    lifted_rolls = [abs(s.box_roll_deg) for s in steps if s.box_z_m > 0.91]
    peak_fc = max((max(s.left_contact_n, s.right_contact_n) for s in steps), default=0.0)
    mean_asym = float(
        np.mean([abs(s.left_arm_torque_norm - s.right_arm_torque_norm) for s in steps]) if steps else 0.0
    )
    violations: list[str] = []
    if peak_fc > limits.max_contact_force_n:
        violations.append(f"excessive_contact_force:{peak_fc:.1f}N")

    metrics = BimanualMetrics(
        max_box_z_m=max((s.box_z_m for s in steps), default=0.0),
        final_box_z_m=steps[-1].box_z_m if steps else 0.0,
        hold_achieved_s=max_hold,
        max_lifted_roll_deg=max(lifted_rolls) if lifted_rolls else 0.0,
        peak_contact_force_n=peak_fc,
        mean_torque_asymmetry=mean_asym,
        duration_s=steps[-1].time_s if steps else 0.0,
        safety_violations=tuple(violations),
    )
    success, failure_mode = _grade_episode(sample, final_status, reported_fault, metrics, limits)
    result = BimanualEpisodeResult(
        controller_name=controller.name,
        sample=sample,
        status=final_status,  # type: ignore[arg-type]
        reported_fault=reported_fault,
        success=success,
        failure_mode=failure_mode,
        metrics=metrics,
    )
    return result, tuple(steps), frames


def run_bimanual_suite(
    controller_name: str,
    episodes_per_tier: int = 6,
    master_seed: int = 42,
    limits: SafetyLimits = SafetyLimits(),
) -> list[BimanualEpisodeResult]:
    """Run paired CRN suite across T0-T4."""
    results: list[BimanualEpisodeResult] = []
    solver = SolverConfig()
    # The built-in controllers only read the nominal IK model and keep their own MjData,
    # so one compile serves every episode of this call.
    ik_model: mujoco.MjModel | None = None
    for tier in PerturbationTier:
        for ep_idx in range(episodes_per_tier):
            sample = sample_bimanual_perturbation(tier, ep_idx, master_seed=master_seed)
            controller = make_bimanual_controller(controller_name)
            if ik_model is None:
                ik_model = build_ai_worker_model(sample=None, solver=solver)
            res, _, _ = _run_episode(controller, sample, ik_model, limits, solver)
            results.append(res)
    return results


def run_gap_sensitivity_sweep(
    controller_name: str = "v0_symmetric",
    limits: SafetyLimits = SafetyLimits(),
) -> list[dict[str, Any]]:
    """One-at-a-Time (OAT) Sim-to-Real gap sensitivity sweep across 5 physical axes."""
    nominal = sample_bimanual_perturbation(PerturbationTier.T0, 0, master_seed=42)
    cases: list[tuple[str, BimanualPerturbation, SolverConfig]] = [
        ("CoM Shift (+10 cm, 2.2 kg)", BimanualPerturbation(**{**asdict(nominal), "com_y_offset_m": 0.10, "ballast_mass_kg": 2.2}), SolverConfig()),
        ("Low Friction (0.50x)", BimanualPerturbation(**{**asdict(nominal), "friction_scale": 0.50, "com_y_offset_m": 0.04}), SolverConfig()),
        ("Actuator Latency (40 ms)", BimanualPerturbation(**{**asdict(nominal), "control_delay_steps": 2, "com_y_offset_m": 0.04}), SolverConfig()),
        ("Box Pose Error (+20 mm)", BimanualPerturbation(**{**asdict(nominal), "box_pos_offset_m": (0.02, 0.02)}), SolverConfig()),
        ("Solver Cone (Pyramidal, impratio=1)", BimanualPerturbation(**{**asdict(nominal), "com_y_offset_m": 0.06, "ballast_mass_kg": 1.6}), SolverConfig(cone="pyramidal", impratio=1.0, noslip_iterations=0)),
    ]
    rows: list[dict[str, Any]] = []
    for label, sample, solver in cases:
        res, _, _ = run_bimanual_episode(make_bimanual_controller(controller_name), sample, limits=limits, solver=solver)
        rows.append(
            {
                "factor": label,
                "success": res.success,
                "failure_mode": res.failure_mode,
                "max_lifted_roll_deg": round(res.metrics.max_lifted_roll_deg, 2),
                "max_box_z_m": round(res.metrics.max_box_z_m, 3),
                "peak_contact_force_n": round(res.metrics.peak_contact_force_n, 1),
            }
        )
    return rows


def save_results_json(results: list[BimanualEpisodeResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "controller": results[0].controller_name if results else "",
        "total_episodes": len(results),
        "total_successes": sum(1 for r in results if r.success),
        "episodes": [asdict(r) for r in results],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
