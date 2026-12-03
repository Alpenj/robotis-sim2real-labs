"""RGB-D backprojection, 6D box surface pose fitting, and ONNX Runtime perception estimators."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime as ort
from scipy import ndimage
from scipy.optimize import least_squares

from .config import Pose6DEstimate
from .perturbations import TABLE_TOP_Z
from .scene import BOX_HALF_X, BOX_HALF_Y, BOX_HALF_Z, CameraIntrinsics


def default_onnx_model_path() -> Path:
    """Return canonical path to Lab 04 trained FP32 ONNX RGB-D segmentation model."""
    return Path(__file__).resolve().parents[2] / "results" / "lab04" / "tote_rgbd_seg_fp32.onnx"


def default_onnx_int8_model_path() -> Path:
    """Return canonical path to Lab 04 quantized INT8 ONNX RGB-D segmentation model."""
    return Path(__file__).resolve().parents[2] / "results" / "lab04" / "tote_rgbd_seg_int8.onnx"


def backproject_rgbd_to_world(
    depth_m: np.ndarray,
    mask: np.ndarray,
    intrinsics: CameraIntrinsics,
    cam_pos: np.ndarray,
    cam_xmat: np.ndarray,
    min_depth_m: float = 0.25,
    max_depth_m: float = 2.20,
) -> np.ndarray:
    """Unproject masked depth pixels into world 3D points (MuJoCo -Z forward, +X right, +Y up)."""
    valid = mask & np.isfinite(depth_m) & (depth_m > min_depth_m) & (depth_m < max_depth_m)
    vs, us = np.nonzero(valid)
    if us.size == 0:
        return np.zeros((0, 3), dtype=np.float64)

    z = depth_m[vs, us].astype(np.float64)
    x_cam = (us.astype(np.float64) - intrinsics.cx) / intrinsics.fx * z
    y_cam = -(vs.astype(np.float64) - intrinsics.cy) / intrinsics.fy * z
    z_cam = -z

    pts_cam = np.stack([x_cam, y_cam, z_cam], axis=1)
    return pts_cam @ cam_xmat.T + cam_pos[None, :]


def _keep_largest_component(mask: np.ndarray, min_pixels: int = 35) -> np.ndarray:
    """Retain the largest 8-connected foreground component to suppress clutter speckles."""
    labeled, n_comp = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.int32))
    if n_comp == 0:
        return np.zeros_like(mask, dtype=bool)
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    best_id = int(np.argmax(counts))
    if int(counts[best_id]) < min_pixels:
        return np.zeros_like(mask, dtype=bool)
    return labeled == best_id


def _box_surface_sdf(
    pts_world: np.ndarray,
    cx: float,
    cy: float,
    cz: float,
    yaw: float,
    half_extents: np.ndarray,
) -> np.ndarray:
    """Exact signed distance from 3D points to the surface of a yaw-rotated axis-aligned box."""
    c_val, s_val = math.cos(yaw), math.sin(yaw)
    dx = pts_world[:, 0] - cx
    dy = pts_world[:, 1] - cy
    dz = pts_world[:, 2] - cz
    # Rotate into box local frame (R_z(-yaw))
    lx = c_val * dx + s_val * dy
    ly = -s_val * dx + c_val * dy
    lz = dz
    d = np.stack([np.abs(lx) - half_extents[0], np.abs(ly) - half_extents[1], np.abs(lz) - half_extents[2]], axis=1)
    outside = np.linalg.norm(np.maximum(d, 0.0), axis=1)
    inside = np.minimum(np.max(d, axis=1), 0.0)
    return outside + inside


def _estimate_top_plane_roll_pitch(top_pts: np.ndarray) -> tuple[float, float]:
    """Estimate box roll and pitch from top-face normal via SVD."""
    if top_pts.shape[0] < 15:
        return 0.0, 0.0
    centered = top_pts - np.mean(top_pts, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[-1]
    if normal[2] < 0.0:
        normal = -normal
    roll = float(math.atan2(-normal[1], max(1e-6, normal[2])))
    pitch = float(math.atan2(normal[0], max(1e-6, normal[2])))
    return float(np.clip(roll, -0.5, 0.5)), float(np.clip(pitch, -0.5, 0.5))


def fit_box_6d_pose_from_points(
    points_world: np.ndarray,
    half_extents: tuple[float, float, float] = (BOX_HALF_X, BOX_HALF_Y, BOX_HALF_Z),
    table_z: float = TABLE_TOP_Z,
    inference_ms: float = 0.0,
) -> Pose6DEstimate:
    """Recover unbiased 6D pose (x, y, z, roll, pitch, yaw) via top-face PCA + 3D surface fitting."""
    empty = Pose6DEstimate((0.0, 0.0, 0.0), 0.0, 0.0, 0.0, 0, 0, 0.0, 1.0, inference_ms, valid=False)
    if points_world.shape[0] < 40:
        return empty

    # Filter workbench surface and far outliers
    z_ok = (points_world[:, 2] > table_z + 0.015) & (points_world[:, 2] < table_z + 0.58)
    pts = points_world[z_ok]
    if pts.shape[0] < 40:
        return empty

    med = np.median(pts, axis=0)
    dists = np.linalg.norm(pts - med, axis=1)
    mad = float(np.median(dists))
    pts = pts[dists <= max(0.22, 3.5 * mad)]
    if pts.shape[0] < 40:
        return empty

    hx, hy, hz = half_extents
    half = np.array([hx, hy, hz], dtype=np.float64)

    # Top face extraction & initial yaw via 2D PCA (long edge = local +Y axis)
    z_top = float(np.percentile(pts[:, 2], 93))
    cz_init = z_top - hz
    top_pts = pts[pts[:, 2] >= z_top - 0.020]
    if top_pts.shape[0] < 20:
        top_pts = pts

    top_xy = top_pts[:, :2]
    xy_mean = np.mean(top_xy, axis=0)
    cov = np.cov((top_xy - xy_mean).T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    v_major = eigvecs[:, int(np.argmax(eigvals))]
    if v_major[1] < 0.0:
        v_major = -v_major
    yaw_init = float(np.clip(math.atan2(-float(v_major[0]), float(v_major[1])), -0.75, 0.75))

    # Oriented bounding-box center on top face reduces partial-viewpoint bias before optimization
    c0, s0 = math.cos(yaw_init), math.sin(yaw_init)
    u_local = c0 * (top_xy[:, 0] - xy_mean[0]) + s0 * (top_xy[:, 1] - xy_mean[1])
    v_local = -s0 * (top_xy[:, 0] - xy_mean[0]) + c0 * (top_xy[:, 1] - xy_mean[1])
    du = 0.5 * (float(np.percentile(u_local, 5)) + float(np.percentile(u_local, 95)))
    dv = 0.5 * (float(np.percentile(v_local, 5)) + float(np.percentile(v_local, 95)))
    cx_init = float(xy_mean[0] + c0 * du - s0 * dv)
    cy_init = float(xy_mean[1] + s0 * du + c0 * dv)

    # Subsample deterministically for fast (<2 ms) robust surface fitting
    if pts.shape[0] > 260:
        idx = np.linspace(0, pts.shape[0] - 1, 260, dtype=np.int32)
        fit_pts = pts[idx]
    else:
        fit_pts = pts

    # Include soft bounding-box center anchor only if side wall depth coverage is sparse
    side_pts = fit_pts[fit_pts[:, 2] < z_top - 0.022]
    anchor_weight = 0.15 if side_pts.shape[0] >= 25 else 0.45

    def residuals(params: np.ndarray) -> np.ndarray:
        cx_p, cy_p, cz_p, yaw_p = float(params[0]), float(params[1]), float(params[2]), float(params[3])
        sdf = _box_surface_sdf(fit_pts, cx_p, cy_p, cz_p, yaw_p, half)
        reg = np.array(
            [
                anchor_weight * (cx_p - cx_init),
                anchor_weight * (cy_p - cy_init),
                0.35 * (cz_p - cz_init),
            ],
            dtype=np.float64,
        )
        return np.concatenate([sdf, reg])

    x0 = np.array([cx_init, cy_init, cz_init, yaw_init], dtype=np.float64)
    lo = np.array([cx_init - 0.12, cy_init - 0.12, max(table_z + 0.03, cz_init - 0.06), -0.85], dtype=np.float64)
    hi = np.array([cx_init + 0.12, cy_init + 0.12, cz_init + 0.06, 0.85], dtype=np.float64)
    sol = least_squares(residuals, x0, bounds=(lo, hi), loss="soft_l1", f_scale=0.008, max_nfev=35)

    cx_f, cy_f, cz_f, yaw_f = (float(sol.x[0]), float(sol.x[1]), float(sol.x[2]), float(sol.x[3]))
    final_sdf = _box_surface_sdf(fit_pts, cx_f, cy_f, cz_f, yaw_f, half)
    fit_rmse = float(np.sqrt(np.mean(final_sdf**2)))
    roll_f, pitch_f = _estimate_top_plane_roll_pitch(top_pts)

    # Confidence combines visible surface support and geometric fit tightness
    support_score = min(1.0, float(pts.shape[0]) / 220.0)
    fit_score = float(np.clip(1.0 - fit_rmse / 0.045, 0.0, 1.0))
    confidence = float(support_score * fit_score)
    return Pose6DEstimate(
        pos_xyz=(cx_f, cy_f, cz_f),
        yaw_rad=yaw_f,
        roll_rad=roll_f,
        pitch_rad=pitch_f,
        mask_pixels=int(points_world.shape[0]),
        valid_points=int(pts.shape[0]),
        confidence=confidence,
        fit_rmse_m=fit_rmse,
        inference_ms=inference_ms,
        valid=confidence >= 0.18,
    )


def preprocess_rgbd_tensor(rgb: np.ndarray, depth_m: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB (H,W,3) and float32 depth_m (H,W) to NCHW float32 tensor (1,4,H,W)."""
    rgb_f = rgb.astype(np.float32) / 255.0
    valid = np.isfinite(depth_m) & (depth_m > 0.25) & (depth_m < 2.20)
    depth_norm = np.where(valid, (np.clip(depth_m, 0.25, 2.20) - 1.0) / 0.5, 0.0).astype(np.float32)
    stacked = np.concatenate([rgb_f, depth_norm[:, :, None]], axis=2)
    return np.transpose(stacked, (2, 0, 1))[None, :, :, :].astype(np.float32)


class RgbdPoseEstimator(Protocol):
    """Protocol for unprivileged RGB-D segmentation and 6D pose estimators."""

    name: str

    def predict(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        intrinsics: CameraIntrinsics,
        cam_pos: np.ndarray,
        cam_xmat: np.ndarray,
    ) -> tuple[np.ndarray, Pose6DEstimate]:
        """Return (predicted_mask_bool, pose_6d_estimate)."""


class ColorCentroidBaselineEstimator:
    """Classical baseline: blue-dominance color mask + raw depth centroid, fixed yaw=0."""

    name = "color_centroid_baseline"

    def predict(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        intrinsics: CameraIntrinsics,
        cam_pos: np.ndarray,
        cam_xmat: np.ndarray,
    ) -> tuple[np.ndarray, Pose6DEstimate]:
        t0 = time.perf_counter()
        r = rgb[:, :, 0].astype(np.int16)
        g = rgb[:, :, 1].astype(np.int16)
        b = rgb[:, :, 2].astype(np.int16)
        raw_mask = (b > 115) & ((b - r) > 45) & ((b - g) > 15)
        mask = _keep_largest_component(raw_mask, min_pixels=30)
        pts = backproject_rgbd_to_world(depth_m, mask, intrinsics, cam_pos, cam_xmat)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        z_ok = (pts[:, 2] > TABLE_TOP_Z + 0.015) & (pts[:, 2] < TABLE_TOP_Z + 0.55) if pts.size else np.array([], bool)
        pts_f = pts[z_ok] if pts.size else pts
        if pts_f.shape[0] < 30:
            est = Pose6DEstimate((0.44, -0.07, TABLE_TOP_Z + BOX_HALF_Z), 0.0, 0.0, 0.0, int(mask.sum()), int(pts_f.shape[0]), 0.0, 1.0, elapsed_ms, valid=False)
            return mask, est

        centroid = np.median(pts_f, axis=0)
        est = Pose6DEstimate(
            pos_xyz=(float(centroid[0]), float(centroid[1]), float(centroid[2] - 0.04)),
            yaw_rad=0.0,
            roll_rad=0.0,
            pitch_rad=0.0,
            mask_pixels=int(mask.sum()),
            valid_points=int(pts_f.shape[0]),
            confidence=min(1.0, float(pts_f.shape[0]) / 200.0),
            fit_rmse_m=0.03,
            inference_ms=elapsed_ms,
            valid=True,
        )
        return mask, est


def _select_workspace_component(
    mask: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    cam_pos: np.ndarray,
    cam_xmat: np.ndarray,
    min_pixels: int = 35,
) -> np.ndarray:
    """Select the largest foreground component whose 3D median lies inside the manipulation workspace."""
    labeled, n_comp = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.int32))
    if n_comp == 0:
        return np.zeros_like(mask, dtype=bool)
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    # Inspect candidate components in descending area order
    for cid in np.argsort(counts)[::-1]:
        if int(counts[cid]) < min_pixels:
            break
        comp = labeled == int(cid)
        pts = backproject_rgbd_to_world(depth_m, comp, intrinsics, cam_pos, cam_xmat)
        if pts.shape[0] < min_pixels:
            continue
        med = np.median(pts, axis=0)
        if 0.24 <= med[0] <= 0.72 and -0.36 <= med[1] <= 0.36 and TABLE_TOP_Z + 0.015 <= med[2] <= TABLE_TOP_Z + 0.48:
            return comp
    return np.zeros_like(mask, dtype=bool)


class OnnxRgbdPoseEstimator:
    """Deep learning RGB-D segmentation in ONNX Runtime + model-based 6D surface pose fit."""

    def __init__(
        self,
        onnx_path: Path | None = None,
        prob_threshold: float = 0.5,
        intra_op_threads: int = 1,
    ) -> None:
        self._onnx_path = onnx_path or default_onnx_model_path()
        if not self._onnx_path.exists():
            raise FileNotFoundError(
                f"Lab 04 ONNX model not found at {self._onnx_path}. "
                "Run `lab04_perception_manipulation.model_train` to train and export it."
            )
        self.name = f"onnx_rgbd_6dpose({self._onnx_path.stem})"
        self._prob_threshold = float(prob_threshold)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = int(intra_op_threads)
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(self._onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        self._output_name = self._session.get_outputs()[0].name
        self.input_shape = tuple(int(d) if isinstance(d, int) else 1 for d in inp.shape)

    def predict_logits(self, rgb: np.ndarray, depth_m: np.ndarray) -> tuple[np.ndarray, float]:
        """Run ONNX Runtime inference and return (logits_hw, inference_ms)."""
        tensor = preprocess_rgbd_tensor(rgb, depth_m)
        t0 = time.perf_counter()
        logits = self._session.run([self._output_name], {self._input_name: tensor})[0][0, 0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return logits.astype(np.float32), elapsed_ms

    def predict(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        intrinsics: CameraIntrinsics,
        cam_pos: np.ndarray,
        cam_xmat: np.ndarray,
    ) -> tuple[np.ndarray, Pose6DEstimate]:
        logits, inf_ms = self.predict_logits(rgb, depth_m)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        raw_mask = probs >= self._prob_threshold
        mask = _select_workspace_component(raw_mask, depth_m, intrinsics, cam_pos, cam_xmat, min_pixels=35)
        pts = backproject_rgbd_to_world(depth_m, mask, intrinsics, cam_pos, cam_xmat)
        est = fit_box_6d_pose_from_points(pts, inference_ms=inf_ms)
        return mask, Pose6DEstimate(
            pos_xyz=est.pos_xyz,
            yaw_rad=est.yaw_rad,
            roll_rad=est.roll_rad,
            pitch_rad=est.pitch_rad,
            mask_pixels=int(mask.sum()),
            valid_points=est.valid_points,
            confidence=est.confidence,
            fit_rmse_m=est.fit_rmse_m,
            inference_ms=inf_ms,
            valid=est.valid,
        )
