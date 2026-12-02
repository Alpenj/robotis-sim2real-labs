"""Paired CRN comparison: ROBOTIS Official K1 ONNX RL Policy vs Model-Based DCM Controller."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from lab02_ai_sapiens.config import LOWER_BODY_GROUPS, PushScenario
from lab02_ai_sapiens.controllers import GRAVITY_MPS2, K1Observation, make_k1_controller
from lab02_ai_sapiens.gauntlet import (
    CONTROL_DT_S,
    EPISODE_DURATION_S,
    FALL_PELVIS_Z_M,
    FALL_TILT_DEG,
    _init_k1_standing,
    _quat_to_roll_pitch,
)
from lab02_ai_sapiens.scene import build_k1_model
from sim2real_core.crn import compare_paired_results, derive_crn_rng
from sim2real_core.video import annotate_hud_frame

from .config import DelayMode, K1RlComparisonSummary, K1RlEpisodeResult
from .onnx_policy import K1OnnxWalkController, projected_gravity_from_quat_wxyz
from .sysid_runners import apply_k1_true_friction

POLICY_SUBTICKS = 5  # 5 * 0.004 s = 0.02 s (50 Hz ONNX policy on top of 250 Hz PD servo)


def build_rl_viability_scenarios(
    impulses_ns: tuple[float, ...] = (6.0, 10.0, 14.0, 18.0, 22.0, 28.0),
    frictions: tuple[float, ...] = (0.15, 0.25, 0.40, 0.65, 0.90),
    master_seed: int = 42,
) -> list[PushScenario]:
    """Generate 6x5 = 30 Paired CRN Impulse x True-Friction scenarios."""
    scenarios: list[PushScenario] = []
    idx = 0
    for imp in impulses_ns:
        for mu in frictions:
            _, h = derive_crn_rng("lab03_k1_rl_vs_dcm", "viability", idx, master_seed=master_seed)
            scenarios.append(
                PushScenario(
                    scenario_id=f"J{int(imp)}_mu{int(round(mu * 100))}",
                    seed_hex=h,
                    impulse_ns=float(imp),
                    push_axis="sagittal",
                    floor_friction=float(mu),
                )
            )
            idx += 1
    return scenarios


def run_k1_unified_episode(
    controller_kind: str,
    scenario: PushScenario,
    delay_mode: DelayMode = "torque",
    policy_dir: Path | None = None,
    record_frames: bool = False,
    camera_name: str = "k1_overview",
    frame_size: tuple[int, int] = (480, 360),
) -> tuple[K1RlEpisodeResult, list[np.ndarray]]:
    """Run one deterministic K1 episode for either `v1_dcm_balance` or `rl_walk_onnx`.

    Both controllers start from the EXACT same keyframe-0 standing state and receive
    identical push impulses, true foot/floor friction, and unprivileged observations.
    """
    model = build_k1_model(scenario)
    apply_k1_true_friction(model, scenario.floor_friction)
    data = mujoco.MjData(model)
    _init_k1_standing(model, data)

    pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    l_foot_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    r_foot_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

    qadr = [int(model.jnt_qposadr[int(model.actuator_trnid[a, 0])]) for a in range(model.nu)]
    dadr = [int(model.jnt_dofadr[int(model.actuator_trnid[a, 0])]) for a in range(model.nu)]
    tau_lim = np.array([float(model.actuator_forcerange[a, 1]) for a in range(model.nu)], dtype=np.float64)
    jnames = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.actuator_trnid[a, 0])) or ""
        for a in range(model.nu)
    ]

    is_rl = controller_kind == "rl_walk_onnx"
    rl_ctrl: K1OnnxWalkController | None = None
    dcm_ctrl = None
    if is_rl:
        rl_ctrl = K1OnnxWalkController(policy_dir=policy_dir)
        rl_ctrl.reset(model)
    else:
        dcm_ctrl = make_k1_controller(controller_kind)
        dcm_ctrl.reset(model)

    substeps = max(1, int(round(CONTROL_DT_S / model.opt.timestep)))
    total_ticks = int(round(EPISODE_DURATION_S / CONTROL_DT_S))
    delay_ticks = max(0, int(round((scenario.control_delay_ms / 1000.0) / CONTROL_DT_S)))

    tau_delay_q: deque[np.ndarray] = deque([np.zeros(model.nu, dtype=np.float64) for _ in range(delay_ticks)])
    q_target_cur = rl_ctrl.spec.default_pos.copy() if rl_ctrl is not None else np.zeros(model.nu, dtype=np.float64)
    q_delay_q: deque[np.ndarray] = deque([q_target_cur.copy() for _ in range(delay_ticks)])

    group_i2t = {g: 0.0 for g in LOWER_BODY_GROUPS}
    group_peak_pct = {g: 0.0 for g in LOWER_BODY_GROUPS}
    total_i2t = 0.0
    peak_torque_ratio = 0.0
    min_pelvis_z = 9.0
    peak_pitch = 0.0
    peak_roll = 0.0
    peak_tilt = 0.0
    fell = False
    fail_reason = "ok"

    frames: list[np.ndarray] = []
    renderer = mujoco.Renderer(model, height=frame_size[1], width=frame_size[0]) if record_frames else None
    push_force_n = scenario.impulse_ns / max(1e-6, scenario.push_duration_s)
    prev_com_xy: np.ndarray | None = None

    try:
        for tick in range(total_ticks):
            t = float(data.time)
            q_j = np.array([data.qpos[a] for a in qadr], dtype=np.float64)
            dq_j = np.array([data.qvel[a] for a in dadr], dtype=np.float64)
            imu_q = data.sensor("imu_quat").data.copy()
            imu_g = data.sensor("imu_gyro").data.copy()
            roll, pitch = _quat_to_roll_pitch(imu_q)

            if is_rl and rl_ctrl is not None:
                if tick % POLICY_SUBTICKS == 0:
                    q_target_cur = rl_ctrl.step_policy(imu_g, imu_q, q_j, dq_j)
                if delay_mode == "position":
                    q_delay_q.append(q_target_cur.copy())
                    q_eff = q_delay_q.popleft()
                    tau_eff = rl_ctrl.compute_pd_torques(q_eff, q_j, dq_j)
                else:
                    tau_cmd = rl_ctrl.compute_pd_torques(q_target_cur, q_j, dq_j)
                    tau_delay_q.append(tau_cmd)
                    tau_eff = tau_delay_q.popleft()
            else:
                assert dcm_ctrl is not None
                com = data.subtree_com[pelvis_bid].copy()
                feet_mid = 0.5 * (data.xpos[l_foot_bid] + data.xpos[r_foot_bid])
                com_rel_xy = com[:2] - feet_mid[:2]
                com_vel_xy = (
                    np.zeros(2, dtype=np.float64) if prev_com_xy is None else (com[:2] - prev_com_xy) / CONTROL_DT_S
                )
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
                tau_cmd = dcm_ctrl.compute_torques(obs)
                tau_delay_q.append(tau_cmd)
                tau_eff = tau_delay_q.popleft()

            data.ctrl[:] = tau_eff
            for _ in range(substeps):
                data.xfrc_applied[torso_bid, :] = 0.0
                if scenario.push_start_s <= data.time < scenario.push_start_s + scenario.push_duration_s:
                    data.xfrc_applied[torso_bid, 0] = push_force_n
                mujoco.mj_step(model, data)

            act_tau = data.actuator_force.copy()
            ratios = np.abs(act_tau) / np.maximum(tau_lim, 1e-6)
            peak_torque_ratio = max(peak_torque_ratio, float(np.max(ratios)))
            total_i2t += float(np.sum(act_tau**2) * CONTROL_DT_S)
            for a_idx, jn in enumerate(jnames):
                for g in LOWER_BODY_GROUPS:
                    if g in jn:
                        group_i2t[g] += float((act_tau[a_idx] ** 2) * CONTROL_DT_S)
                        group_peak_pct[g] = max(group_peak_pct[g], float(ratios[a_idx] * 100.0))

            pelvis_z = float(data.xpos[pelvis_bid, 2])
            min_pelvis_z = min(min_pelvis_z, pelvis_z)
            p_deg, r_deg = abs(math.degrees(pitch)), abs(math.degrees(roll))
            pg = projected_gravity_from_quat_wxyz(data.sensor("imu_quat").data.copy())
            tilt_deg = math.degrees(math.acos(float(np.clip(-pg[2], -1.0, 1.0))))
            peak_pitch = max(peak_pitch, p_deg)
            peak_roll = max(peak_roll, r_deg)
            peak_tilt = max(peak_tilt, tilt_deg)

            if renderer is not None and tick % 10 == 0:
                renderer.update_scene(data, camera=camera_name)
                raw_frame = renderer.render().copy()
                label = "ROBOTIS ONNX RL (walk_default)" if is_rl else "Model-Based DCM (v1_dcm_balance)"
                badge_ok = pelvis_z >= FALL_PELVIS_Z_M and tilt_deg <= FALL_TILT_DEG
                annotated = annotate_hud_frame(
                    raw_frame,
                    title=f"{label} | J={scenario.impulse_ns:.0f} N*s, mu={scenario.floor_friction:.2f}",
                    subtitle=f"t={t:.2f}s | z={pelvis_z:.2f}m | tilt={tilt_deg:.1f}deg | x={data.xpos[pelvis_bid,0]:+.2f}m",
                    badge="STABLE" if badge_ok else "FALL",
                    badge_color=(34, 139, 84) if badge_ok else (196, 48, 43),
                )
                frames.append(annotated)

            if pelvis_z < FALL_PELVIS_Z_M or p_deg > FALL_TILT_DEG or r_deg > FALL_TILT_DEG:
                fell = True
                fail_reason = "fall_pelvis_drop" if pelvis_z < FALL_PELVIS_Z_M else "fall_tilt_exceeded"
                break
    finally:
        if renderer is not None:
            renderer.close()

    res = K1RlEpisodeResult(
        controller_name=controller_kind,
        scenario_id=scenario.scenario_id,
        seed_hex=scenario.seed_hex,
        impulse_ns=scenario.impulse_ns,
        floor_friction=scenario.floor_friction,
        control_delay_ms=scenario.control_delay_ms,
        delay_mode=delay_mode,
        success=not fell,
        failure_mode=fail_reason,
        min_pelvis_z_m=round(min_pelvis_z, 4),
        final_pelvis_z_m=round(float(data.xpos[pelvis_bid, 2]), 4),
        peak_pitch_deg=round(peak_pitch, 2),
        peak_roll_deg=round(peak_roll, 2),
        peak_tilt_deg=round(peak_tilt, 2),
        final_pelvis_x_m=round(float(data.xpos[pelvis_bid, 0]), 3),
        peak_torque_ratio=round(peak_torque_ratio, 3),
        total_thermal_i2t=round(total_i2t, 1),
        group_thermal_i2t={k: round(v, 1) for k, v in group_i2t.items()},
        group_peak_torque_pct={k: round(v, 1) for k, v in group_peak_pct.items()},
        duration_s=round(float(data.time), 3),
    )
    return res, frames


def run_rl_vs_model_benchmark(
    master_seed: int = 42,
    policy_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Paired CRN Viability Map + Dual-Mode Latency Cliff + Thermal comparison."""
    scenarios = build_rl_viability_scenarios(master_seed=master_seed)
    dcm_results = [run_k1_unified_episode("v1_dcm_balance", sc, delay_mode="torque")[0] for sc in scenarios]
    rl_results = [
        run_k1_unified_episode("rl_walk_onnx", sc, delay_mode="position", policy_dir=policy_dir)[0]
        for sc in scenarios
    ]

    verdict = compare_paired_results(dcm_results, rl_results, alpha=0.025, min_discordant=6)

    dcm_surv_i2t = [r.total_thermal_i2t for r in dcm_results if r.success]
    rl_surv_i2t = [r.total_thermal_i2t for r in rl_results if r.success]
    # Also compute thermal load on mutually survived pairs (apples-to-apples!)
    mutual_dcm_i2t = [
        d.total_thermal_i2t for d, r in zip(dcm_results, rl_results, strict=True) if d.success and r.success
    ]
    mutual_rl_i2t = [
        r.total_thermal_i2t for d, r in zip(dcm_results, rl_results, strict=True) if d.success and r.success
    ]

    summary = K1RlComparisonSummary(
        total_pairs=verdict.total_pairs,
        dcm_survived=verdict.baseline_successes,
        rl_survived=verdict.candidate_successes,
        n01_rl_only=verdict.n01_candidate_only,
        n10_dcm_only=verdict.n10_baseline_only,
        p_value=verdict.p_value,
        verdict=verdict.verdict,
        safety_regression=verdict.safety_regression,
        dcm_mean_i2t_survived=round(float(np.mean(dcm_surv_i2t)) if dcm_surv_i2t else 0.0, 1),
        rl_mean_i2t_survived=round(float(np.mean(rl_surv_i2t)) if rl_surv_i2t else 0.0, 1),
    )

    # Latency cliff sweep at J=10 N*s, mu=0.65 across 3 control-bus architectures
    delays_torque = (0, 4, 8, 12, 16, 20, 24, 28, 32)
    delays_pos = (0, 8, 16, 24, 32, 40, 60, 80, 100)
    latency_rows: dict[str, list[dict[str, Any]]] = {
        "dcm_torque_delay": [],
        "rl_torque_delay": [],
        "rl_position_delay": [],
    }
    for i, d_ms in enumerate(delays_torque):
        _, h = derive_crn_rng("lab03_latency", f"t{d_ms}", i, master_seed=master_seed)
        sc = PushScenario(f"lat_t_{d_ms}ms", h, impulse_ns=10.0, floor_friction=0.65, control_delay_ms=d_ms)
        r_dcm, _ = run_k1_unified_episode("v1_dcm_balance", sc, delay_mode="torque")
        r_rl_t, _ = run_k1_unified_episode("rl_walk_onnx", sc, delay_mode="torque", policy_dir=policy_dir)
        latency_rows["dcm_torque_delay"].append(
            {
                "delay_ms": d_ms,
                "success": r_dcm.success,
                "peak_tilt_deg": r_dcm.peak_tilt_deg,
                "total_thermal_i2t": r_dcm.total_thermal_i2t,
            }
        )
        latency_rows["rl_torque_delay"].append(
            {
                "delay_ms": d_ms,
                "success": r_rl_t.success,
                "peak_tilt_deg": r_rl_t.peak_tilt_deg,
                "total_thermal_i2t": r_rl_t.total_thermal_i2t,
            }
        )

    for i, d_ms in enumerate(delays_pos):
        _, h = derive_crn_rng("lab03_latency", f"p{d_ms}", i, master_seed=master_seed)
        sc = PushScenario(f"lat_p_{d_ms}ms", h, impulse_ns=10.0, floor_friction=0.65, control_delay_ms=d_ms)
        r_rl_p, _ = run_k1_unified_episode("rl_walk_onnx", sc, delay_mode="position", policy_dir=policy_dir)
        latency_rows["rl_position_delay"].append(
            {
                "delay_ms": d_ms,
                "success": r_rl_p.success,
                "peak_tilt_deg": r_rl_p.peak_tilt_deg,
                "total_thermal_i2t": r_rl_p.total_thermal_i2t,
            }
        )

    return {
        "summary": asdict(summary),
        "mutual_survived_pairs": len(mutual_dcm_i2t),
        "mutual_dcm_mean_i2t": round(float(np.mean(mutual_dcm_i2t)) if mutual_dcm_i2t else 0.0, 1),
        "mutual_rl_mean_i2t": round(float(np.mean(mutual_rl_i2t)) if mutual_rl_i2t else 0.0, 1),
        "dcm_episodes": [asdict(r) for r in dcm_results],
        "rl_episodes": [asdict(r) for r in rl_results],
        "latency_sweeps": latency_rows,
    }
