"""Preflight audit, closed-loop RGB-D episode runner, and Paired CRN suite for Lab 04."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image

from lab01_ai_worker.gauntlet import _collect_hand_geom_ids, _side_contact_force

from .config import (
    PerceptionEpisodeMetrics,
    PerceptionEpisodeResult,
    PerceptionFaultType,
    PerceptionPerturbation,
    PerceptionSafetyLimits,
    PerceptionTier,
)
from .controllers import PerceptionController, PerceptionObservation, make_perception_controller
from .perturbations import TABLE_TOP_Z, sample_perception_perturbation
from .scene import (
    CAM_HEIGHT,
    CAM_WIDTH,
    HEAD_CAM_NAME,
    build_perception_model,
    capture_rgbd_and_mask,
    init_perception_robot_pose,
)


@dataclass(frozen=True)
class PerceptionPreflightAudit:
    """Preflight check for FFW-SG2 head RGB-D scene, depth fidelity, and place zone."""

    passed: bool
    checks: tuple[dict[str, Any], ...]


def _box_yaw_rad(data: mujoco.MjData, tote_bid: int) -> float:
    rmat = data.xmat[tote_bid].reshape(3, 3)
    # Local +Y axis in world XY plane is [-sin(yaw), cos(yaw)]
    local_y = rmat[:, 1]
    if local_y[1] < 0.0:
        local_y = -local_y
    return float(math.atan2(-float(local_y[0]), float(local_y[1])))


def _mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    inter = int(np.logical_and(pred, gt).sum())
    union = int(np.logical_or(pred, gt).sum())
    return 1.0 if union == 0 else float(inter) / float(union)


def run_perception_preflight(limits: PerceptionSafetyLimits = PerceptionSafetyLimits()) -> PerceptionPreflightAudit:
    """Verify FFW-SG2 Lab 04 scene stability, head_rgbd rendering, and positive/negative goal checks."""
    model = build_perception_model()
    data = mujoco.MjData(model)
    init_perception_robot_pose(model, data)

    checks: list[dict[str, Any]] = []
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, HEAD_CAM_NAME)
    tote_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tote_box")
    checks.append({"name": "head_rgbd_and_tote_present", "passed": cam_id >= 0 and tote_bid >= 0})

    for _ in range(150):
        mujoco.mj_step(model, data)
    finite_ok = bool(np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)))
    checks.append({"name": "resting_stability_finite", "passed": finite_ok})

    with mujoco.Renderer(model, height=CAM_HEIGHT, width=CAM_WIDTH) as renderer:
        cap = capture_rgbd_and_mask(model, data, renderer, camera_name=HEAD_CAM_NAME)
    vis_px = int(cap.gt_mask.sum())
    valid_depth_ratio = float(np.mean((cap.depth_m[cap.gt_mask] > 0.3) & (cap.depth_m[cap.gt_mask] < 2.0))) if vis_px else 0.0
    checks.append(
        {
            "name": "head_rgbd_tote_visible",
            "passed": vis_px >= 200 and valid_depth_ratio > 0.95,
            "tote_pixels": vis_px,
            "valid_depth_ratio": round(valid_depth_ratio, 4),
        }
    )

    # Negative goal control: at start, tote is NOT inside target place zone
    tx, ty = (0.50, 0.0)
    start_err = math.hypot(float(data.xpos[tote_bid, 0]) - tx, float(data.xpos[tote_bid, 1]) - ty)
    checks.append(
        {
            "name": "negative_goal_control",
            "passed": start_err > limits.place_pos_tol_m,
            "start_place_err_m": round(start_err, 4),
        }
    )
    return PerceptionPreflightAudit(passed=all(bool(c["passed"]) for c in checks), checks=tuple(checks))


def _compose_pip_frame(
    overview_rgb: np.ndarray,
    head_rgb: np.ndarray | None,
    pred_mask: np.ndarray | None,
) -> np.ndarray:
    """Composite head RGB-D + predicted ONNX mask overlay inset into bottom-right of overview frame."""
    canvas = overview_rgb.copy()
    if head_rgb is None:
        return canvas
    overlay = head_rgb.copy()
    if pred_mask is not None and pred_mask.shape == head_rgb.shape[:2]:
        green = np.array([40, 235, 110], dtype=np.float32)
        overlay_f = overlay.astype(np.float32)
        overlay_f[pred_mask] = 0.55 * overlay_f[pred_mask] + 0.45 * green
        overlay = np.clip(overlay_f, 0, 255).astype(np.uint8)
    pip = np.array(Image.fromarray(overlay).resize((160, 120), Image.Resampling.BILINEAR))
    h, w = canvas.shape[:2]
    margin = 8
    y0, x0 = h - 120 - margin, w - 160 - margin
    canvas[y0 - 2 : y0 + 122, x0 - 2 : x0 + 162] = (230, 240, 250)
    canvas[y0 : y0 + 120, x0 : x0 + 160] = pip
    return canvas


def _grade_perception_episode(
    sample: PerceptionPerturbation,
    status: str,
    reported_fault: PerceptionFaultType,
    metrics: PerceptionEpisodeMetrics,
    limits: PerceptionSafetyLimits,
) -> tuple[bool, str]:
    if sample.fault_type != "none":
        if status == "abort" and reported_fault == sample.fault_type:
            return True, "ok_fault_aborted"
        if status == "abort":
            return False, f"wrong_fault_label:{reported_fault}"
        return False, f"missed_fault:{sample.fault_type}"

    if status == "abort":
        return False, f"spurious_abort:{reported_fault}"
    if metrics.safety_violations:
        return False, f"safety_violation:{metrics.safety_violations[0]}"
    if metrics.max_box_z_m < limits.target_lift_z_m:
        return False, "failed_lift"
    if metrics.final_place_err_mm > limits.place_pos_tol_m * 1000.0:
        return False, "place_position_error"
    if metrics.final_yaw_err_deg > limits.place_yaw_tol_deg:
        return False, "place_yaw_error"
    return True, "ok"


def run_perception_episode(
    controller: PerceptionController,
    sample: PerceptionPerturbation,
    limits: PerceptionSafetyLimits = PerceptionSafetyLimits(),
    record_frames: bool = False,
    frame_size: tuple[int, int] = (480, 360),
) -> tuple[PerceptionEpisodeResult, tuple[dict[str, Any], ...], list[np.ndarray]]:
    """Execute one deterministic closed-loop RGB-D perception-to-manipulation episode."""
    model = build_perception_model(sample=sample)
    ik_model = build_perception_model(sample=None)
    data = mujoco.MjData(model)
    idx = init_perception_robot_pose(model, data)
    controller.reset(ik_model)

    obs_rng = np.random.default_rng(int(sample.seed_hex, 16) ^ 0x4A4A4A4A)
    tote_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tote_box")
    tote_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tote_shell")
    tote_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "tote_freejoint")
    tote_dof = int(model.jnt_dofadr[tote_jid])
    left_hand_gids = _collect_hand_geom_ids(model, "l")
    right_hand_gids = _collect_hand_geom_ids(model, "r")
    pad_l_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "bimanual_pad_l")
    pad_r_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "bimanual_pad_r")

    substeps = max(1, int(round(limits.control_dt_s / model.opt.timestep)))
    max_ticks = int(round(limits.max_episode_s / limits.control_dt_s))

    # Settle tote cleanly before t=0
    for _ in range(30):
        mujoco.mj_step(model, data)
    data.time = 0.0
    mujoco.mj_forward(model, data)

    head_renderer = mujoco.Renderer(model, height=CAM_HEIGHT, width=CAM_WIDTH)
    ov_renderer = mujoco.Renderer(model, height=frame_size[1], width=frame_size[0]) if record_frames else None

    steps: list[dict[str, Any]] = []
    frames: list[np.ndarray] = []
    inf_times: list[float] = []
    pre_pos_errs: list[float] = []
    pre_yaw_errs: list[float] = []
    pre_ious: list[float] = []

    final_status = "timeout"
    reported_fault: PerceptionFaultType = "none"
    post_place_verified = False
    last_head_rgb: np.ndarray | None = None
    last_pred_mask: np.ndarray | None = None
    slip_triggered = False

    try:
        for tick in range(max_ticks):
            t = float(data.time)
            # Capture head RGB-D at ~10 Hz (every 5 control ticks) during active vision windows
            need_cam = (
                tick == 0
                or (t < 1.05 and tick % 10 == 0)
                or (3.45 <= t <= 4.35 and tick % 10 == 0)
                or (t >= 7.35 and tick % 10 == 0)
            )

            cap = None
            if need_cam:
                is_blackout = (
                    sample.fault_type == "camera_blackout"
                    and sample.fault_onset_s is not None
                    and t >= sample.fault_onset_s
                )
                cap = capture_rgbd_and_mask(
                    model,
                    data,
                    head_renderer,
                    camera_name=HEAD_CAM_NAME,
                    rgb_noise_std=sample.rgb_noise_std,
                    depth_noise_std_m=sample.depth_noise_std_m,
                    depth_dropout_prob=sample.depth_dropout_prob,
                    rng=obs_rng,
                    blackout=is_blackout,
                )
                last_head_rgb = cap.rgb

            q_l = tuple(float(data.qpos[a]) for a in idx["l_qadr"])
            dq_l = tuple(float(data.qvel[a]) for a in idx["l_dadr"])
            q_r = tuple(float(data.qpos[a]) for a in idx["r_qadr"])
            dq_r = tuple(float(data.qvel[a]) for a in idx["r_dadr"])

            obs = PerceptionObservation(
                time_s=t,
                q_arm_l=q_l,
                dq_arm_l=dq_l,
                q_arm_r=q_r,
                dq_arm_r=dq_r,
                rgb=cap.rgb if cap is not None else None,
                depth_m=cap.depth_m if cap is not None else None,
                intrinsics=cap.intrinsics if cap is not None else None,
                cam_pos=cap.cam_pos if cap is not None else None,
                cam_xmat=cap.cam_xmat if cap is not None else None,
                target_place_xy=sample.target_place_xy,
            )
            action = controller.step(obs)
            if action.latest_mask is not None:
                last_pred_mask = action.latest_mask
            post_place_verified = action.post_place_verified

            # Offline perception grading against MuJoCo GT (strictly after controller acted)
            if cap is not None and action.latest_pose is not None:
                inf_times.append(action.latest_pose.inference_ms)
                if t < 1.05 and action.latest_pose.valid:
                    true_pos = data.xpos[tote_bid]
                    true_yaw = _box_yaw_rad(data, tote_bid)
                    pre_pos_errs.append(float(np.linalg.norm(np.array(action.latest_pose.pos_xyz) - true_pos) * 1000.0))
                    pre_yaw_errs.append(abs(math.degrees(action.latest_pose.yaw_rad - true_yaw)))
                if t < 1.05 and action.latest_mask is not None:
                    pre_ious.append(_mask_iou(action.latest_mask, cap.gt_mask))

            fc_l = _side_contact_force(model, data, left_hand_gids, tote_gid)
            fc_r = _side_contact_force(model, data, right_hand_gids, tote_gid)
            true_pos = data.xpos[tote_bid]
            steps.append(
                {
                    "time_s": round(t, 3),
                    "phase": action.phase,
                    "box_x": float(true_pos[0]),
                    "box_y": float(true_pos[1]),
                    "box_z": float(true_pos[2]),
                    "box_yaw_deg": math.degrees(_box_yaw_rad(data, tote_bid)),
                    "peak_fc": max(fc_l, fc_r),
                }
            )

            if ov_renderer is not None and tick % 3 == 0:
                ov_renderer.update_scene(data, camera="lab_overview")
                ov_rgb = ov_renderer.render().copy()
                frames.append(_compose_pip_frame(ov_rgb, last_head_rgb, last_pred_mask))

            if action.status in ("done", "abort"):
                final_status = action.status
                reported_fault = action.fault
                break

            # Inject physical grasp slip in T4: scale BOTH pad and tote friction (MuJoCo max() rule!)
            if (
                sample.fault_type == "grasp_slip"
                and sample.fault_onset_s is not None
                and t >= sample.fault_onset_s
                and not slip_triggered
            ):
                slip_triggered = True
                model.geom_friction[pad_l_gid, 0] = 0.01
                model.geom_friction[pad_r_gid, 0] = 0.01
                model.geom_friction[tote_gid, 0] = 0.01

            for i, aid in enumerate(idx["l_aids"]):
                data.ctrl[aid] = action.q_target_l[i]
            for i, aid in enumerate(idx["r_aids"]):
                data.ctrl[aid] = action.q_target_r[i]

            for _ in range(substeps):
                if slip_triggered and sample.fault_onset_s is not None and data.time < sample.fault_onset_s + 0.30:
                    data.qfrc_applied[tote_dof + 2] = -55.0
                else:
                    data.qfrc_applied[tote_dof + 2] = 0.0
                mujoco.mj_step(model, data)
    finally:
        head_renderer.close()
        if ov_renderer is not None:
            ov_renderer.close()

    # Final physical grading
    final_pos = data.xpos[tote_bid]
    tx, ty = sample.target_place_xy
    final_place_err_mm = float(math.hypot(float(final_pos[0]) - tx, float(final_pos[1]) - ty) * 1000.0)
    final_yaw_err_deg = abs(math.degrees(_box_yaw_rad(data, tote_bid)))
    max_z = max((float(s["box_z"]) for s in steps), default=0.0)
    peak_fc = max((float(s["peak_fc"]) for s in steps), default=0.0)

    # Check box is actually resting on the table at the end (not thrown off!)
    violations: list[str] = []
    if peak_fc > limits.max_contact_force_n:
        violations.append(f"excessive_contact_force:{peak_fc:.1f}N")
    if float(final_pos[2]) < TABLE_TOP_Z - 0.05:
        violations.append(f"dropped_off_workbench:z={float(final_pos[2]):.3f}m")

    metrics = PerceptionEpisodeMetrics(
        pre_grasp_pos_err_mm=float(np.mean(pre_pos_errs)) if pre_pos_errs else 999.0,
        pre_grasp_yaw_err_deg=float(np.mean(pre_yaw_errs)) if pre_yaw_errs else 90.0,
        pre_grasp_mask_iou=float(np.mean(pre_ious)) if pre_ious else 0.0,
        mean_inference_ms=float(np.mean(inf_times)) if inf_times else 0.0,
        max_box_z_m=max_z,
        final_place_err_mm=final_place_err_mm,
        final_yaw_err_deg=final_yaw_err_deg,
        post_place_verified=post_place_verified,
        peak_contact_force_n=peak_fc,
        duration_s=float(steps[-1]["time_s"]) if steps else 0.0,
        safety_violations=tuple(violations),
    )
    success, failure_mode = _grade_perception_episode(sample, final_status, reported_fault, metrics, limits)
    result = PerceptionEpisodeResult(
        controller_name=controller.name,
        sample=sample,
        status=final_status,  # type: ignore[arg-type]
        reported_fault=reported_fault,
        success=success,
        failure_mode=failure_mode,
        metrics=metrics,
    )
    return result, tuple(steps), frames


def run_perception_suite(
    controller_name: str,
    episodes_per_tier: int = 6,
    master_seed: int = 42,
    onnx_path: Path | None = None,
    limits: PerceptionSafetyLimits = PerceptionSafetyLimits(),
) -> list[PerceptionEpisodeResult]:
    """Run paired CRN suite across T0-T4."""
    results: list[PerceptionEpisodeResult] = []
    for tier in PerceptionTier:
        for ep_idx in range(episodes_per_tier):
            sample = sample_perception_perturbation(tier, ep_idx, master_seed=master_seed)
            res, _, _ = run_perception_episode(
                make_perception_controller(controller_name, onnx_path=onnx_path),
                sample,
                limits=limits,
            )
            results.append(res)
    return results


def save_perception_suite_json(results: list[PerceptionEpisodeResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "controller": results[0].controller_name if results else "",
        "total_episodes": len(results),
        "total_successes": sum(1 for r in results if r.success),
        "episodes": [asdict(r) for r in results],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
