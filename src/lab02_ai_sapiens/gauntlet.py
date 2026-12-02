"""Push-recovery runner, 2D viability map, latency cliff sweep, and preflight audit."""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from sim2real_core.crn import derive_crn_rng

from .config import (
    K1_JOINT_SPECS,
    LOWER_BODY_GROUPS,
    K1EpisodeMetrics,
    K1EpisodeResult,
    K1StepTelemetry,
    PushScenario,
)
from .controllers import GRAVITY_MPS2, K1BalanceController, K1Observation, make_k1_controller
from .scene import build_k1_model

CONTROL_DT_S = 0.004  # 250 Hz inner torque loop (typical DYNAMIXEL-Q bus)
EPISODE_DURATION_S = 3.2
FALL_PELVIS_Z_M = 0.56
FALL_TILT_DEG = 42.0


@dataclass(frozen=True)
class K1PreflightAudit:
    """Positive/negative standing and fall-detection preflight audit."""

    passed: bool
    checks: tuple[dict[str, Any], ...]


def _quat_to_roll_pitch(quat: np.ndarray) -> tuple[float, float]:
    """Convert wxyz quaternion to roll and pitch (rad)."""
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)
    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = math.asin(float(sinp))
    return roll, pitch


def _init_k1_standing(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    for jname, (q0, _, _) in K1_JOINT_SPECS.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = q0
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def run_k1_episode(
    controller: K1BalanceController,
    scenario: PushScenario,
    record_frames: bool = False,
    camera_name: str = "k1_overview",
    frame_size: tuple[int, int] = (480, 360),
) -> tuple[K1EpisodeResult, tuple[K1StepTelemetry, ...], list[np.ndarray]]:
    """Run one deterministic AI SAPIENS K1 rev2 push-recovery episode."""
    model = build_k1_model(scenario)
    data = mujoco.MjData(model)
    _init_k1_standing(model, data)
    controller.reset(model)

    pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    l_foot_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    r_foot_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

    qadr = [int(model.jnt_qposadr[int(model.actuator_trnid[a, 0])]) for a in range(model.nu)]
    dadr = [int(model.jnt_dofadr[int(model.actuator_trnid[a, 0])]) for a in range(model.nu)]
    tau_lim = np.array([float(model.actuator_forcerange[a, 1]) for a in range(model.nu)], dtype=np.float64)
    jnames = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.actuator_trnid[a, 0])) or "" for a in range(model.nu)]

    substeps = max(1, int(round(CONTROL_DT_S / model.opt.timestep)))
    total_ticks = int(round(EPISODE_DURATION_S / CONTROL_DT_S))
    delay_ticks = max(0, int(round((scenario.control_delay_ms / 1000.0) / CONTROL_DT_S)))
    delay_q: deque[np.ndarray] = deque([np.zeros(model.nu, dtype=np.float64) for _ in range(delay_ticks)])

    group_i2t = {g: 0.0 for g in LOWER_BODY_GROUPS}
    group_peak_pct = {g: 0.0 for g in LOWER_BODY_GROUPS}
    total_i2t = 0.0

    steps: list[K1StepTelemetry] = []
    frames: list[np.ndarray] = []
    renderer = mujoco.Renderer(model, height=frame_size[1], width=frame_size[0]) if record_frames else None

    push_force_n = scenario.impulse_ns / max(1e-6, scenario.push_duration_s)
    prev_com_xy: np.ndarray | None = None
    fell = False
    fail_reason = "ok"

    try:
        for tick in range(total_ticks):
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
            delay_q.append(tau_cmd)
            tau_eff = delay_q.popleft()
            data.ctrl[:] = tau_eff

            # Step physics with external torso impulse in push window
            for _ in range(substeps):
                data.xfrc_applied[torso_bid, :] = 0.0
                if scenario.push_start_s <= data.time < scenario.push_start_s + scenario.push_duration_s:
                    if scenario.push_axis == "sagittal":
                        data.xfrc_applied[torso_bid, 0] = push_force_n
                    else:
                        data.xfrc_applied[torso_bid, 1] = push_force_n
                mujoco.mj_step(model, data)

            # Accumulate DYNAMIXEL-Q thermal proxy integral(tau^2 dt) and peak utilization
            act_tau = data.actuator_force.copy()
            ratios = np.abs(act_tau) / np.maximum(tau_lim, 1e-6)
            total_i2t += float(np.sum(act_tau**2) * CONTROL_DT_S)
            for a_idx, jn in enumerate(jnames):
                for g in LOWER_BODY_GROUPS:
                    if g in jn:
                        group_i2t[g] += float((act_tau[a_idx] ** 2) * CONTROL_DT_S)
                        group_peak_pct[g] = max(group_peak_pct[g], float(ratios[a_idx] * 100.0))

            omega_n = math.sqrt(GRAVITY_MPS2 / com_h)
            dcm_x = float(com_rel_xy[0] + com_vel_xy[0] / omega_n)
            dcm_y = float(com_rel_xy[1] + com_vel_xy[1] / omega_n)
            pelvis_z = float(data.xpos[pelvis_bid, 2])
            p_deg, r_deg = math.degrees(pitch), math.degrees(roll)

            if tick % 5 == 0:
                steps.append(
                    K1StepTelemetry(
                        time_s=t,
                        pelvis_z_m=pelvis_z,
                        pitch_deg=p_deg,
                        roll_deg=r_deg,
                        dcm_err_x_m=dcm_x,
                        dcm_err_y_m=dcm_y,
                        max_torque_ratio=float(np.max(ratios)),
                    )
                )

            if renderer is not None and tick % 10 == 0:
                renderer.update_scene(data, camera=camera_name)
                frames.append(renderer.render().copy())

            if pelvis_z < FALL_PELVIS_Z_M or abs(p_deg) > FALL_TILT_DEG or abs(r_deg) > FALL_TILT_DEG:
                fell = True
                fail_reason = "fall_pelvis_drop" if pelvis_z < FALL_PELVIS_Z_M else "fall_tilt_exceeded"
                break
    finally:
        if renderer is not None:
            renderer.close()

    metrics = K1EpisodeMetrics(
        min_pelvis_z_m=min((s.pelvis_z_m for s in steps), default=0.0),
        final_pelvis_z_m=steps[-1].pelvis_z_m if steps else 0.0,
        peak_pitch_deg=max((abs(s.pitch_deg) for s in steps), default=0.0),
        peak_roll_deg=max((abs(s.roll_deg) for s in steps), default=0.0),
        peak_dcm_err_m=max((math.hypot(s.dcm_err_x_m, s.dcm_err_y_m) for s in steps), default=0.0),
        peak_torque_ratio=max((s.max_torque_ratio for s in steps), default=0.0),
        group_thermal_i2t={k: round(v, 1) for k, v in group_i2t.items()},
        group_peak_torque_pct={k: round(v, 1) for k, v in group_peak_pct.items()},
        total_thermal_i2t=round(total_i2t, 1),
        duration_s=steps[-1].time_s if steps else 0.0,
    )
    result = K1EpisodeResult(
        controller_name=controller.name,
        scenario=scenario,
        success=not fell,
        failure_mode=fail_reason,
        metrics=metrics,
    )
    return result, tuple(steps), frames


def run_k1_preflight() -> K1PreflightAudit:
    """Verify K1 stands stably at 0 N*s impulse and falls at 55 N*s extreme impulse."""
    _, h0 = derive_crn_rng("lab02_k1", "preflight", 0)
    _, h1 = derive_crn_rng("lab02_k1", "preflight", 1)
    s_nom = PushScenario("preflight_nom", h0, impulse_ns=0.0, floor_friction=0.80)
    s_ext = PushScenario("preflight_extreme", h1, impulse_ns=55.0, floor_friction=0.80)

    r_nom, _, _ = run_k1_episode(make_k1_controller("v0_pd_fixed"), s_nom)
    r_ext, _, _ = run_k1_episode(make_k1_controller("v0_pd_fixed"), s_ext)

    checks = (
        {"name": "nominal_zero_push_stand", "passed": r_nom.success, "final_z_m": round(r_nom.metrics.final_pelvis_z_m, 3)},
        {"name": "extreme_impulse_fall_control", "passed": not r_ext.success, "failure_mode": r_ext.failure_mode},
    )
    return K1PreflightAudit(passed=all(bool(c["passed"]) for c in checks), checks=checks)


def build_viability_grid_scenarios(
    impulses_ns: tuple[float, ...] = (6.0, 10.0, 14.0, 18.0, 22.0),
    frictions: tuple[float, ...] = (0.35, 0.50, 0.65, 0.80, 1.00),
    push_axis: str = "sagittal",
    master_seed: int = 42,
) -> list[PushScenario]:
    """Generate deterministic 5x5 paired Impulse x Friction viability grid."""
    scenarios: list[PushScenario] = []
    idx = 0
    for imp in impulses_ns:
        for mu in frictions:
            _, h = derive_crn_rng("lab02_k1_grid", push_axis, idx, master_seed=master_seed)
            scenarios.append(
                PushScenario(
                    scenario_id=f"{push_axis}_J{int(imp)}_mu{int(mu*100)}",
                    seed_hex=h,
                    impulse_ns=imp,
                    push_axis=push_axis,  # type: ignore[arg-type]
                    floor_friction=mu,
                )
            )
            idx += 1
    return scenarios


def run_viability_grid(
    controller_name: str,
    scenarios: list[PushScenario],
) -> list[K1EpisodeResult]:
    return [run_k1_episode(make_k1_controller(controller_name), sc)[0] for sc in scenarios]


def run_latency_cliff_sweep(
    controller_name: str,
    delays_ms: tuple[int, ...] = (0, 4, 8, 12, 16, 20, 24),
    impulse_ns: float = 10.0,
    floor_friction: float = 0.65,
) -> list[dict[str, Any]]:
    """Measure push-recovery survival and DCM margin across actuator latency (0-24 ms)."""
    rows: list[dict[str, Any]] = []
    for i, d_ms in enumerate(delays_ms):
        _, h = derive_crn_rng("lab02_k1_latency", f"d{d_ms}", i)
        sc = PushScenario(
            scenario_id=f"latency_{d_ms}ms",
            seed_hex=h,
            impulse_ns=impulse_ns,
            floor_friction=floor_friction,
            control_delay_ms=d_ms,
        )
        res, _, _ = run_k1_episode(make_k1_controller(controller_name), sc)
        rows.append(
            {
                "delay_ms": d_ms,
                "success": res.success,
                "peak_pitch_deg": round(res.metrics.peak_pitch_deg, 2),
                "peak_dcm_err_m": round(res.metrics.peak_dcm_err_m, 4),
                "total_thermal_i2t": res.metrics.total_thermal_i2t,
            }
        )
    return rows


def save_k1_results(results: list[K1EpisodeResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "controller": results[0].controller_name if results else "",
        "total": len(results),
        "survived": sum(1 for r in results if r.success),
        "episodes": [asdict(r) for r in results],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
