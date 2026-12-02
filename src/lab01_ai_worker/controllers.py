"""Unprivileged bimanual controllers for ROBOTIS AI Worker (FFW-SG2)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Protocol

import mujoco
import numpy as np

from .config import FaultType
from .scene import BOX_HALF_Y, NOMINAL_BOX_POS

ARM_L_JOINTS = tuple(f"arm_l_joint{i}" for i in range(1, 8))
ARM_R_JOINTS = tuple(f"arm_r_joint{i}" for i in range(1, 8))
POSTURE_L = np.array([-0.55, 0.35, 0.25, -1.35, 0.0, 0.0, 0.0], dtype=np.float64)
POSTURE_R = np.array([-0.55, -0.35, -0.25, -1.35, 0.0, 0.0, 0.0], dtype=np.float64)


@dataclass(frozen=True)
class BimanualObservation:
    """Unprivileged deployment-only sensor observation for AI Worker."""

    time_s: float
    q_arm_l: tuple[float, ...]
    dq_arm_l: tuple[float, ...]
    q_arm_r: tuple[float, ...]
    dq_arm_r: tuple[float, ...]
    tau_arm_l: tuple[float, ...]
    tau_arm_r: tuple[float, ...]
    detected_box_pos: tuple[float, float, float]
    detected_box_roll_rad: float


@dataclass(frozen=True)
class BimanualAction:
    """7-DoF left + 7-DoF right arm joint targets at 50 Hz."""

    q_target_l: tuple[float, ...]
    q_target_r: tuple[float, ...]
    phase: str
    status: Literal["running", "done", "abort"] = "running"
    fault: FaultType = "none"


class BimanualController(Protocol):
    """Protocol implemented by all Lab 01 bimanual controllers."""

    name: str

    def reset(self, ik_model: mujoco.MjModel) -> None:
        """Reset internal state using only the nominal robot kinematic model."""

    def step(self, obs: BimanualObservation) -> BimanualAction:
        """Compute next bimanual joint targets from unprivileged observations."""


class _ArmIkHelper:
    """Fast 7-DoF Damped Least Squares position IK with posture nullspace."""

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
        damping: float = 0.05,
        max_step_rad: float = 0.14,
    ) -> np.ndarray:
        qadr = self.l_qadr if side == "l" else self.r_qadr
        dadr = self.l_dadr if side == "l" else self.r_dadr
        jids = self.l_jids if side == "l" else self.r_jids
        site_id = self.l_site if side == "l" else self.r_site
        q_post = POSTURE_L if side == "l" else POSTURE_R

        q_work = q_cur.copy()
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)

        for _ in range(4):
            for idx, adr in enumerate(qadr):
                self.data.qpos[adr] = q_work[idx]
            mujoco.mj_fwdPosition(self.model, self.data)
            err = np.clip(target_pos - self.data.site_xpos[site_id], -0.05, 0.05)

            mujoco.mj_jacSite(self.model, self.data, jacp, None, site_id)
            j_arm = jacp[:, dadr]
            jjt = j_arm @ j_arm.T + (damping**2) * np.eye(3)
            j_pinv = j_arm.T @ np.linalg.inv(jjt)
            dq_task = j_pinv @ err
            null_proj = np.eye(7) - j_pinv @ j_arm
            dq_null = 0.12 * (null_proj @ (q_post - q_work))
            q_work = q_work + np.clip(dq_task + dq_null, -0.18, 0.18)
            for idx, jid in enumerate(jids):
                lo, hi = self.model.jnt_range[jid]
                q_work[idx] = float(np.clip(q_work[idx], lo, hi))

        delta = np.clip(q_work - q_cur, -max_step_rad, max_step_rad)
        return q_cur + delta


class SymmetricOpenLoopController:
    """v0 Baseline: open-loop symmetric bimanual squeeze & lift."""

    name = "v0_symmetric"

    def __init__(self) -> None:
        self._ik: _ArmIkHelper | None = None

    def reset(self, ik_model: mujoco.MjModel) -> None:
        self._ik = _ArmIkHelper(ik_model)

    def step(self, obs: BimanualObservation) -> BimanualAction:
        assert self._ik is not None
        t = obs.time_s
        bx, by, bz0 = NOMINAL_BOX_POS

        if t < 1.0:
            phase = "approach"
            y_off, z_cmd = BOX_HALF_Y + 0.055, bz0
        elif t < 1.8:
            phase = "squeeze"
            alpha = (t - 1.0) / 0.8
            y_off = BOX_HALF_Y + 0.055 - alpha * (0.055 + 0.018)
            z_cmd = bz0
        elif t < 4.6:
            phase = "lift"
            alpha = (t - 1.8) / 2.8
            y_off = BOX_HALF_Y - 0.022
            z_cmd = bz0 + alpha * 0.25
        else:
            phase = "hold"
            y_off = BOX_HALF_Y - 0.022
            z_cmd = bz0 + 0.25

        tgt_l = np.array([bx, by + y_off, z_cmd], dtype=np.float64)
        tgt_r = np.array([bx, by - y_off, z_cmd], dtype=np.float64)
        ql = self._ik.solve_side("l", np.array(obs.q_arm_l), tgt_l)
        qr = self._ik.solve_side("r", np.array(obs.q_arm_r), tgt_r)
        status: Literal["running", "done"] = "done" if t >= 6.0 else "running"
        return BimanualAction(tuple(ql.tolist()), tuple(qr.tolist()), phase, status=status)


class LoadBalancedBimanualController:
    """v1/v2 Closed-loop CoM load-balancing & tilt-leveling bimanual controller."""

    name = "v1_load_balanced"

    def __init__(self, enable_fault_supervisor: bool = False) -> None:
        self._fault_supervisor = enable_fault_supervisor
        if enable_fault_supervisor:
            self.name = "v2_fault_aware"
        self._ik: _ArmIkHelper | None = None
        self._box_est: np.ndarray | None = None
        self._roll_int = 0.0
        self._prev_raw_box: np.ndarray | None = None
        self._freeze_s = 0.0
        self._stall_s = 0.0
        self._last_q_cmd_l: np.ndarray | None = None
        self._hold_s = 0.0

    def reset(self, ik_model: mujoco.MjModel) -> None:
        self._ik = _ArmIkHelper(ik_model)
        self._box_est = None
        self._roll_int = 0.0
        self._prev_raw_box = None
        self._freeze_s = 0.0
        self._stall_s = 0.0
        self._last_q_cmd_l = None
        self._hold_s = 0.0

    def _check_faults(self, obs: BimanualObservation, phase: str) -> FaultType:
        if not self._fault_supervisor:
            return "none"

        raw_box = np.array(obs.detected_box_pos, dtype=np.float64)
        if self._prev_raw_box is not None and phase == "lift" and obs.time_s > 2.8:
            if float(np.linalg.norm(raw_box - self._prev_raw_box)) < 1e-10:
                self._freeze_s += 0.02
            else:
                self._freeze_s = 0.0
            if self._freeze_s >= 0.44:
                return "vision_freeze"
        self._prev_raw_box = raw_box.copy()

        if self._last_q_cmd_l is not None and phase in ("squeeze", "lift", "hold"):
            err_l = float(np.linalg.norm(self._last_q_cmd_l - np.array(obs.q_arm_l)))
            vel_l = float(np.linalg.norm(obs.dq_arm_l))
            if err_l > 0.14 and vel_l < 0.035:
                self._stall_s += 0.02
            else:
                self._stall_s = 0.0
            if self._stall_s >= 0.44:
                return "arm_l_stall"
        return "none"

    def step(self, obs: BimanualObservation) -> BimanualAction:
        assert self._ik is not None
        t = obs.time_s
        raw_box = np.array(obs.detected_box_pos, dtype=np.float64)
        if self._box_est is None:
            self._box_est = raw_box.copy()
        elif t < 1.85:
            # Lock horizontal grasp anchor before lift to prevent delay-induced lateral chasing
            self._box_est = 0.75 * self._box_est + 0.25 * raw_box
        else:
            self._box_est[2] = 0.70 * self._box_est[2] + 0.30 * raw_box[2]

        bx, by = float(self._box_est[0]), float(self._box_est[1])
        bz_cur = float(self._box_est[2])
        bz0 = NOMINAL_BOX_POS[2]
        # Low-pass filter roll to maintain phase margin under 20-40 ms actuator latency
        self._roll_int = 0.85 * self._roll_int + 0.15 * obs.detected_box_roll_rad
        roll_filt = self._roll_int

        if t < 1.0:
            phase = "approach"
            y_l = by + BOX_HALF_Y + 0.055
            y_r = by - BOX_HALF_Y - 0.055
            z_l = z_r = bz0
        elif t < 1.9:
            phase = "squeeze"
            alpha = (t - 1.0) / 0.9
            sq = 0.026
            y_l = by + BOX_HALF_Y + 0.055 - alpha * (0.055 + sq)
            y_r = by - BOX_HALF_Y - 0.055 + alpha * (0.055 + sq)
            z_l = z_r = bz0
        else:
            lift_alpha = min(1.0, (t - 1.9) / 2.7)
            phase = "lift" if lift_alpha < 1.0 else "hold"

            # Delay-safe damped differential leveling (phase-margin preserved up to 40 ms latency)
            dz_comp = float(np.clip(0.085 * roll_filt, -0.022, 0.022))

            base_sq = 0.028
            sq_l = base_sq + max(0.0, -0.025 * roll_filt)
            sq_r = base_sq + max(0.0, 0.025 * roll_filt)

            z_cmd = bz0 + lift_alpha * 0.26
            z_l = z_cmd - dz_comp
            z_r = z_cmd + dz_comp
            y_l = by + BOX_HALF_Y - sq_l
            y_r = by - BOX_HALF_Y + sq_r

            if bz_cur >= 0.99 and abs(math.degrees(obs.detected_box_roll_rad)) <= 12.0:
                self._hold_s += 0.02
            else:
                self._hold_s = 0.0

        fault = self._check_faults(obs, phase)
        if fault != "none":
            return BimanualAction(
                q_target_l=obs.q_arm_l,
                q_target_r=obs.q_arm_r,
                phase="abort",
                status="abort",
                fault=fault,
            )

        tgt_l = np.array([bx, y_l, z_l], dtype=np.float64)
        tgt_r = np.array([bx, y_r, z_r], dtype=np.float64)
        ql = self._ik.solve_side("l", np.array(obs.q_arm_l), tgt_l)
        qr = self._ik.solve_side("r", np.array(obs.q_arm_r), tgt_r)
        self._last_q_cmd_l = ql.copy()

        status: Literal["running", "done"] = "done" if (self._hold_s >= 0.90 or t >= 6.4) else "running"
        return BimanualAction(tuple(ql.tolist()), tuple(qr.tolist()), phase, status=status)


def make_bimanual_controller(name: str) -> BimanualController:
    """Factory returning a fresh Lab 01 controller instance."""
    if name == "v0_symmetric":
        return SymmetricOpenLoopController()
    if name == "v1_load_balanced":
        return LoadBalancedBimanualController(enable_fault_supervisor=False)
    if name == "v2_fault_aware":
        return LoadBalancedBimanualController(enable_fault_supervisor=True)
    raise ValueError(f"Unknown Lab 01 controller: {name}")
