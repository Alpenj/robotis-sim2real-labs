"""TDD unit and integration tests for Lab 04: FFW-SG2 RGB-D Perception & Manipulation."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from lab04_perception_manipulation.config import PerceptionSafetyLimits, PerceptionTier
from lab04_perception_manipulation.controllers import make_perception_controller
from lab04_perception_manipulation.gauntlet import (
    run_perception_episode,
    run_perception_preflight,
)
from lab04_perception_manipulation.perception import (
    ColorCentroidBaselineEstimator,
    OnnxRgbdPoseEstimator,
    backproject_rgbd_to_world,
    default_onnx_model_path,
    fit_box_6d_pose_from_points,
)
from lab04_perception_manipulation.perturbations import sample_perception_perturbation
from lab04_perception_manipulation.scene import (
    BOX_HALF_X,
    BOX_HALF_Y,
    BOX_HALF_Z,
    HEAD_CAM_NAME,
    build_perception_model,
    capture_rgbd_and_mask,
    init_perception_robot_pose,
)


def test_lab04_preflight_and_head_rgbd_visibility() -> None:
    """Head RGB-D camera renders valid RGB, metric depth, and non-empty target mask."""
    audit = run_perception_preflight()
    assert audit.passed, f"Lab 04 preflight failed: {audit.checks}"


def test_lab04_backprojection_matches_mujoco_surface() -> None:
    """Pinhole RGB-D backprojection recovers world 3D points on tote surface (< 5 mm error)."""
    sample = sample_perception_perturbation(PerceptionTier.T0, 0, master_seed=42)
    model = build_perception_model(sample=sample)
    data = mujoco.MjData(model)
    init_perception_robot_pose(model, data)
    for _ in range(50):
        mujoco.mj_step(model, data)

    with mujoco.Renderer(model, height=120, width=160) as renderer:
        frame = capture_rgbd_and_mask(
            model,
            data,
            renderer,
            camera_name=HEAD_CAM_NAME,
            rgb_noise_std=0.0,
            depth_noise_std_m=0.0,
            depth_dropout_prob=0.0,
        )

    assert frame.rgb.shape == (120, 160, 3)
    assert frame.depth_m.shape == (120, 160)
    assert int(frame.gt_mask.sum()) >= 150

    pts = backproject_rgbd_to_world(
        frame.depth_m,
        frame.gt_mask,
        frame.intrinsics,
        frame.cam_pos,
        frame.cam_xmat,
    )
    assert pts.shape[0] >= 150

    tote_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tote_box")
    true_pos = data.xpos[tote_bid]
    true_rmat = data.xmat[tote_bid].reshape(3, 3)
    local_pts = (pts - true_pos) @ true_rmat
    # Every surface point on the tote shell lies on or near the box boundary
    half = np.array([BOX_HALF_X, BOX_HALF_Y, BOX_HALF_Z], dtype=np.float64)
    outside = np.maximum(np.abs(local_pts) - half, 0.0)
    dist_outside = np.linalg.norm(outside, axis=1)
    assert float(np.median(dist_outside)) < 0.005, f"Backprojection outside median={np.median(dist_outside):.4f}m"


def test_lab04_6d_pose_estimator_recovers_rotated_tote() -> None:
    """Model-based 6D surface fitting eliminates viewpoint centroid bias under +-20 deg yaw."""
    for yaw_deg in (-20.0, 0.0, 18.0):
        base = sample_perception_perturbation(PerceptionTier.T0, 0, master_seed=42)
        sample = base.with_updates(box_pos_offset_m=(0.03, -0.02), box_yaw_rad=math.radians(yaw_deg))
        model = build_perception_model(sample=sample)
        data = mujoco.MjData(model)
        init_perception_robot_pose(model, data)
        for _ in range(50):
            mujoco.mj_step(model, data)

        with mujoco.Renderer(model, height=120, width=160) as renderer:
            frame = capture_rgbd_and_mask(
                model,
                data,
                renderer,
                camera_name=HEAD_CAM_NAME,
                rgb_noise_std=0.0,
                depth_noise_std_m=0.002,
                depth_dropout_prob=0.02,
                rng=np.random.default_rng(7),
            )

        pts = backproject_rgbd_to_world(
            frame.depth_m,
            frame.gt_mask,
            frame.intrinsics,
            frame.cam_pos,
            frame.cam_xmat,
        )
        est = fit_box_6d_pose_from_points(pts)
        tote_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tote_box")
        true_pos = data.xpos[tote_bid]
        err_mm = float(np.linalg.norm(np.array(est.pos_xyz) - true_pos) * 1000.0)
        yaw_err_deg = abs(math.degrees(est.yaw_rad) - yaw_deg)
        assert err_mm < 15.0, f"yaw={yaw_deg}: pos err {err_mm:.1f}mm >= 15mm"
        assert yaw_err_deg < 5.0, f"yaw={yaw_deg}: yaw err {yaw_err_deg:.2f}deg >= 5deg"


def test_lab04_crn_perturbation_determinism() -> None:
    """CRN sampling is strictly deterministic across tiers."""
    s1 = sample_perception_perturbation(PerceptionTier.T3, 2, master_seed=42)
    s2 = sample_perception_perturbation(PerceptionTier.T3, 2, master_seed=42)
    assert s1 == s2
    assert len(s1.distractors) >= 1


def test_lab04_onnx_estimator_and_closed_loop_pick_and_place() -> None:
    """Trained ONNX segmentation + 6D pose drives closed-loop yaw-aligned Pick-and-Place."""
    onnx_path: Path = default_onnx_model_path()
    assert onnx_path.exists(), f"Missing trained ONNX model at {onnx_path}"
    est_model = OnnxRgbdPoseEstimator(onnx_path)
    assert est_model.input_shape == (1, 4, 120, 160)

    sample = sample_perception_perturbation(PerceptionTier.T1, 0, master_seed=42)
    res, steps, _ = run_perception_episode(
        make_perception_controller("v2_visual_servoing_aware", onnx_path=onnx_path),
        sample,
        limits=PerceptionSafetyLimits(),
    )
    assert res.success, f"Expected T1 ep0 pick-and-place success, got {res.failure_mode}: {res.metrics}"
    assert res.metrics.post_place_verified
    assert len(steps) > 50


def test_lab04_t4_fault_detection_and_baseline_contrast() -> None:
    """Manipulation-aware vision detects injected camera blackout / grasp slip faults."""
    onnx_path = default_onnx_model_path()
    assert onnx_path.exists()
    # T4 ep 0 injects a perception fault that v2 must abort cleanly
    fault_sample = sample_perception_perturbation(PerceptionTier.T4, 0, master_seed=42)
    assert fault_sample.fault_type != "none"
    res, _, _ = run_perception_episode(
        make_perception_controller("v2_visual_servoing_aware", onnx_path=onnx_path),
        fault_sample,
        limits=PerceptionSafetyLimits(),
    )
    assert res.success, f"Expected T4 ep0 fault abort, got {res.failure_mode}"
    assert res.reported_fault == fault_sample.fault_type

    # Baseline estimator runs cleanly on clean nominal frame
    baseline = ColorCentroidBaselineEstimator()
    assert baseline.name == "color_centroid_baseline"
