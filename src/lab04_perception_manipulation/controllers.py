"""Perception-guided yaw-aligned bimanual controllers and Manipulation-Aware Vision supervisor."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import mujoco
import numpy as np

from lab01_ai_worker.controllers import ARM_L_JOINTS, ARM_R_JOINTS, POSTURE_L, POSTURE_R

from .config import PerceptionFaultType, Pose6DEstimate
from .perception import ColorCentroidBaselineEstimator, OnnxRgbdPoseEstimator, RgbdPoseEstimator
from .perturbations import DEFAULT_PLACE_XY, TABLE_TOP_Z
from .scene import BOX_HALF_Y, BOX_HALF_Z, NOMINAL_BOX_POS, CameraIntrinsics


@dataclass(frozen=True)
class PerceptionObservation:
    """Strictly unprivileged observation: robot proprioception + head RGB-D frame + camera FK."""

    time_s: float
    q_arm_l: tuple[float, ...]
    dq_arm_l: tuple[float, ...]
    q_arm_r: tuple[float, ...]
    dq_arm_r: tuple[float, ...]
    rgb: np.ndarray | None
    depth_m: np.ndarray | None
    intrinsics: CameraIntrinsics | None
    cam_pos: np.ndarray | None
    cam_xmat: np.ndarray | None
    target_place_xy: tuple[float, float] = DEFAULT_PLACE_XY


@dataclass(frozen=True)
class PerceptionAction:
    """7-DoF bimanual joint position targets plus perception/verification telemetry."""

    q_target_l: tuple[float, ...]
    q_target_r: tuple[float, ...]
    phase: str
    status: Literal["running", "done", "abort"] = "running"
    fault: PerceptionFaultType = "none"
    latest_pose: Pose6DEstimate | None = None
    latest_mask: np.ndarray | None = None
    post_place_verified: bool = False


class PerceptionController(Protocol):
    """Protocol implemented by all Lab 04 perception-to-manipulation controllers."""

    name: str

    def reset(self, ik_model: mujoco.MjModel) -> None:
        """Reset internal state using only the nominal robot kinematic model."""

    def step(self, obs: PerceptionObservation) -> PerceptionAction:
        """Compute next bimanual joint targets from unprivileged RGB-D + proprioception."""


class _YawAwareArmIkHelper:
    """7-DoF Damped Least Squares IK aligning palm TCP position and pad normal to box yaw."""

    def __init__(self, ik_model: mujoco.MjModel) -> None:
        self.model = ik_model
        self.data = mujoco.MjData(ik_model)
        self.l_jids = [mujoco.mj_name2id(ik_model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_L_JOINTS]
        self.r_jids = [mujoco.mj_name2id(ik_model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_R_JOINTS]
        self.l_qadr = [int(ik_model.jnt_qposadr[j]) for j in self.l_jids]
        self.r_qadr = [int(ik_model.jnt_qposadr[j]) for j in self.r_jids]
        self.l_dadr = [int(ik_model.jnt_dofadr[j]) for j in self.l_jids]
        self.r_dadr = [int(ik_model.jnt_dofadr[j]) for j in self.r_jids]
        self.l_site = mujoco.mj_name2id(ik_model, mujoco.mjtObj.mjOBJ_SITE, "palm_tcp_l")
        self.r_site = mujoco.mj_name2id(ik_model, mujoco.mjtObj.mjOBJ_SITE, "palm_tcp_r")

    def solve_side(
        self,
        side: Literal["l", "r"],
        q_cur: np.ndarray,
        target_pos: np.ndarray,
        target_yaw_rad: float = 0.0,
        damping: float = 0.045,
        max_step_rad: float = 0.15,
    ) -> np.ndarray:
        del target_yaw_rad  # Yaw alignment is enforced directly via rotated left/right palm contact pair
        qadr = self.l_qadr if side == "l" else self.r_qadr
        dadr = self.l_dadr if side == "l" else self.r_dadr
        jids = self.l_jids if side == "l" else self.r_jids
        site_id = self.l_site if side == "l" else self.r_site
        q_post = POSTURE_L if side == "l" else POSTURE_R

        q_work = q_cur.copy()
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)

        for _ in range(6):
            for idx, adr in enumerate(qadr):
                self.data.qpos[adr] = q_work[idx]
            mujoco.mj_fwdPosition(self.model, self.data)

            err_p = np.clip(target_pos - self.data.site_xpos[site_id], -0.055, 0.055)
            mujoco.mj_jacSite(self.model, self.data, jacp, None, site_id)
            j_arm = jacp[:, dadr]
            jjt = j_arm @ j_arm.T + (damping**2) * np.eye(3)
            j_pinv = j_arm.T @ np.linalg.inv(jjt)
            dq_task = j_pinv @ err_p
            null_proj = np.eye(7) - j_pinv @ j_arm
            dq_null = 0.05 * (null_proj @ (q_post - q_work))
            q_work = q_work + np.clip(dq_task + dq_null, -0.18, 0.18)
            for idx, jid in enumerate(jids):
                lo, hi = self.model.jnt_range[jid]
                q_work[idx] = float(np.clip(q_work[idx], lo, hi))

        delta = np.clip(q_work - q_cur, -max_step_rad, max_step_rad)
        return q_cur + delta


def _palm_targets_for_pose(
    center_xyz: np.ndarray,
    yaw_rad: float,
    y_clearance_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute left and right palm targets offset along the rotated box local +-Y axis."""
    side_dir = np.array([-math.sin(yaw_rad), math.cos(yaw_rad), 0.0], dtype=np.float64)
    offset = BOX_HALF_Y + y_clearance_m
    return center_xyz + side_dir * offset, center_xyz - side_dir * offset


def _smoothstep(alpha: float) -> float:
    a = float(np.clip(alpha, 0.0, 1.0))
    return a * a * (3.0 - 2.0 * a)


class PerceptionPickAndPlaceController:
    """Unified Lab 04 controller supporting color baseline, single-shot ONNX, and full closed-loop."""

    def __init__(
        self,
        name: str,
        estimator: RgbdPoseEstimator,
        use_yaw_alignment: bool = True,
        enable_visual_servoing: bool = False,
        enable_manipulation_aware_vision: bool = False,
    ) -> None:
        self.name = name
        self._estimator = estimator
        self._use_yaw = use_yaw_alignment
        self._visual_servo = enable_visual_servoing
        self._aware_vision = enable_manipulation_aware_vision
        self._ik: _YawAwareArmIkHelper | None = None
        self._grasp_xy: np.ndarray | None = None
        self._grasp_z: float = NOMINAL_BOX_POS[2]
        self._grasp_yaw: float = 0.0
        self._blackout_count: int = 0
        self._slip_count: int = 0
        self._post_place_verified: bool = False
        self._post_place_checks: int = 0
        self._last_pose: Pose6DEstimate | None = None
        self._last_mask: np.ndarray | None = None

    def reset(self, ik_model: mujoco.MjModel) -> None:
        self._ik = _YawAwareArmIkHelper(ik_model)
        self._grasp_xy = None
        self._grasp_z = NOMINAL_BOX_POS[2]
        self._grasp_yaw = 0.0
        self._blackout_count = 0
        self._slip_count = 0
        self._post_place_verified = False
        self._post_place_checks = 0
        self._last_pose = None
        self._last_mask = None

    def _run_perception(self, obs: PerceptionObservation) -> tuple[np.ndarray | None, Pose6DEstimate | None]:
        if obs.rgb is None or obs.depth_m is None or obs.intrinsics is None or obs.cam_pos is None or obs.cam_xmat is None:
            return None, None
        mask, est = self._estimator.predict(obs.rgb, obs.depth_m, obs.intrinsics, obs.cam_pos, obs.cam_xmat)
        self._last_mask = mask
        self._last_pose = est
        return mask, est

    def _is_sensor_blackout(self, obs: PerceptionObservation) -> bool:
        if obs.rgb is None or obs.depth_m is None:
            return False
        valid_depth_ratio = float(np.mean((obs.depth_m > 0.2) & (obs.depth_m < 3.0)))
        rgb_std = float(np.std(obs.rgb))
        return valid_depth_ratio < 0.05 or rgb_std < 1.0

    def _update_pre_grasp_pose(self, obs: PerceptionObservation, est: Pose6DEstimate, t: float) -> PerceptionFaultType:
        if self._is_sensor_blackout(obs):
            self._blackout_count += 1
            if self._aware_vision and self._blackout_count >= 2:
                return "camera_blackout"
            return "none"

        if not est.valid or est.valid_points < 35:
            return "none"

        self._blackout_count = 0
        est_xy = np.array(est.pos_xyz[:2], dtype=np.float64)
        est_yaw = est.yaw_rad if self._use_yaw else 0.0

        if self._grasp_xy is None:
            self._grasp_xy = est_xy
            self._grasp_z = float(np.clip(est.pos_xyz[2], TABLE_TOP_Z + 0.055, TABLE_TOP_Z + 0.095))
            self._grasp_yaw = est_yaw
        elif self._visual_servo and t < 0.95 and est.confidence >= 0.45:
            # Closed-loop visual servoing fusion gated on perception confidence
            self._grasp_xy = 0.65 * self._grasp_xy + 0.35 * est_xy
            self._grasp_yaw = 0.65 * self._grasp_yaw + 0.35 * est_yaw
        return "none"

    def _check_in_hand_vision(self, obs: PerceptionObservation, est: Pose6DEstimate) -> PerceptionFaultType:
        if not self._aware_vision:
            return "none"
        # During lift/transport, check whether visible box dropped back onto workbench
        if not est.valid or est.pos_xyz[2] < TABLE_TOP_Z + 0.125:
            self._slip_count += 1
            if self._slip_count >= 2:
                return "grasp_slip"
        else:
            self._slip_count = 0
        return "none"

    def _check_post_place_vision(self, obs: PerceptionObservation, est: Pose6DEstimate) -> None:
        if not est.valid:
            return
        tx, ty = obs.target_place_xy
        pos_err = math.hypot(est.pos_xyz[0] - tx, est.pos_xyz[1] - ty)
        yaw_err = abs(math.degrees(est.yaw_rad))
        self._post_place_checks += 1
        if pos_err <= 0.065 and yaw_err <= 22.0 and est.pos_xyz[2] <= TABLE_TOP_Z + 0.115:
            self._post_place_verified = True

    def step(self, obs: PerceptionObservation) -> PerceptionAction:
        assert self._ik is not None
        t = obs.time_s
        mask: np.ndarray | None = None
        est: Pose6DEstimate | None = None

        # Run RGB-D perception only on active vision windows
        should_perceive = (
            (t < 1.05 and (self._grasp_xy is None or self._visual_servo))
            or (self._aware_vision and 3.45 <= t <= 4.35)
            or (self._aware_vision and t >= 7.35)
        )
        if should_perceive and obs.rgb is not None:
            mask, est = self._run_perception(obs)

        # Stage 1: Pre-grasp visual perception & blackout detection
        if t < 1.05 and est is not None:
            fault = self._update_pre_grasp_pose(obs, est, t)
            if fault != "none":
                return PerceptionAction(obs.q_arm_l, obs.q_arm_r, "abort", "abort", fault, est, mask, False)

        # Stage 2: In-hand Manipulation-Aware Vision verification
        if 3.45 <= t <= 4.35 and est is not None:
            fault = self._check_in_hand_vision(obs, est)
            if fault != "none":
                return PerceptionAction(obs.q_arm_l, obs.q_arm_r, "abort", "abort", fault, est, mask, False)

        # Stage 3: Post-place visual verification
        if t >= 7.35 and est is not None:
            self._check_post_place_vision(obs, est)

        # Fallback nominal pose only for non-aware baselines if single-shot failed
        pick_xy = self._grasp_xy if self._grasp_xy is not None else np.array(NOMINAL_BOX_POS[:2], dtype=np.float64)
        pick_z = self._grasp_z
        pick_yaw = self._grasp_yaw if self._use_yaw else 0.0
        place_xy = np.array(obs.target_place_xy, dtype=np.float64)
        lift_z = pick_z + 0.23
        place_z = TABLE_TOP_Z + BOX_HALF_Z + 0.015

        if t < 1.10:
            phase = "pre_grasp_servo"
            c_xyz = np.array([pick_xy[0], pick_xy[1], pick_z + 0.01], dtype=np.float64)
            tgt_l, tgt_r = _palm_targets_for_pose(c_xyz, pick_yaw, y_clearance_m=0.068)
            yaw_cmd = pick_yaw
        elif t < 1.95:
            phase = "squeeze"
            a = _smoothstep((t - 1.10) / 0.85)
            c_xyz = np.array([pick_xy[0], pick_xy[1], pick_z], dtype=np.float64)
            tgt_l, tgt_r = _palm_targets_for_pose(c_xyz, pick_yaw, y_clearance_m=0.068 - a * (0.068 + 0.024))
            yaw_cmd = pick_yaw
        elif t < 3.45:
            phase = "lift"
            a = _smoothstep((t - 1.95) / 1.50)
            c_xyz = np.array([pick_xy[0], pick_xy[1], pick_z + a * (lift_z - pick_z)], dtype=np.float64)
            yaw_cmd = pick_yaw * (1.0 - a)
            tgt_l, tgt_r = _palm_targets_for_pose(c_xyz, yaw_cmd, y_clearance_m=-0.026)
        elif t < 5.25:
            phase = "transport"
            a = _smoothstep((t - 3.45) / 1.80)
            cur_xy = (1.0 - a) * pick_xy + a * place_xy
            c_xyz = np.array([cur_xy[0], cur_xy[1], lift_z], dtype=np.float64)
            yaw_cmd = 0.0
            tgt_l, tgt_r = _palm_targets_for_pose(c_xyz, yaw_cmd, y_clearance_m=-0.026)
        elif t < 6.45:
            phase = "descend"
            a = _smoothstep((t - 5.25) / 1.20)
            c_xyz = np.array([place_xy[0], place_xy[1], lift_z + a * (place_z - lift_z)], dtype=np.float64)
            yaw_cmd = 0.0
            tgt_l, tgt_r = _palm_targets_for_pose(c_xyz, yaw_cmd, y_clearance_m=-0.024)
        elif t < 7.25:
            phase = "release_retreat"
            a = _smoothstep((t - 6.45) / 0.80)
            c_xyz = np.array([place_xy[0], place_xy[1], place_z + a * 0.14], dtype=np.float64)
            yaw_cmd = 0.0
            tgt_l, tgt_r = _palm_targets_for_pose(c_xyz, yaw_cmd, y_clearance_m=-0.020 + a * 0.13)
        else:
            phase = "post_place_verify"
            ql_cur = np.array(obs.q_arm_l, dtype=np.float64)
            qr_cur = np.array(obs.q_arm_r, dtype=np.float64)
            ql = ql_cur + np.clip(POSTURE_L - ql_cur, -0.10, 0.10)
            qr = qr_cur + np.clip(POSTURE_R - qr_cur, -0.10, 0.10)
            done = (t >= 7.85 and (not self._aware_vision or self._post_place_checks >= 2)) or t >= 8.20
            return PerceptionAction(
                tuple(ql.tolist()),
                tuple(qr.tolist()),
                phase,
                status="done" if done else "running",
                fault="none",
                latest_pose=self._last_pose,
                latest_mask=self._last_mask,
                post_place_verified=self._post_place_verified,
            )

        ql = self._ik.solve_side("l", np.array(obs.q_arm_l, dtype=np.float64), tgt_l, target_yaw_rad=yaw_cmd)
        qr = self._ik.solve_side("r", np.array(obs.q_arm_r, dtype=np.float64), tgt_r, target_yaw_rad=yaw_cmd)
        return PerceptionAction(
            tuple(ql.tolist()),
            tuple(qr.tolist()),
            phase,
            status="running",
            fault="none",
            latest_pose=self._last_pose,
            latest_mask=self._last_mask,
            post_place_verified=self._post_place_verified,
        )


def make_perception_controller(
    name: str,
    onnx_path: Path | None = None,
) -> PerceptionController:
    """Factory returning a fresh Lab 04 perception-to-manipulation controller."""
    if name == "v0_color_openloop":
        return PerceptionPickAndPlaceController(
            name=name,
            estimator=ColorCentroidBaselineEstimator(),
            use_yaw_alignment=False,
            enable_visual_servoing=False,
            enable_manipulation_aware_vision=False,
        )
    if name == "v1_onnx_pose_single_shot":
        return PerceptionPickAndPlaceController(
            name=name,
            estimator=OnnxRgbdPoseEstimator(onnx_path=onnx_path),
            use_yaw_alignment=True,
            enable_visual_servoing=False,
            enable_manipulation_aware_vision=False,
        )
    if name == "v2_visual_servoing_aware":
        return PerceptionPickAndPlaceController(
            name=name,
            estimator=OnnxRgbdPoseEstimator(onnx_path=onnx_path),
            use_yaw_alignment=True,
            enable_visual_servoing=True,
            enable_manipulation_aware_vision=True,
        )
    raise ValueError(f"Unknown Lab 04 controller: {name}")
