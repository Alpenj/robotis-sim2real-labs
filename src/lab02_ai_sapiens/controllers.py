"""Standing balance controllers for ROBOTIS AI SAPIENS K1 rev2."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import mujoco
import numpy as np

from .config import K1_JOINT_SPECS

GRAVITY_MPS2 = 9.81


@dataclass(frozen=True)
class K1Observation:
    """Unprivileged humanoid sensor state (joint encoders + IMU + CoM/feet kinematics)."""

    time_s: float
    q_joints: np.ndarray  # (23,) joint angles
    dq_joints: np.ndarray  # (23,) joint velocities
    pitch_rad: float
    roll_rad: float
    gyro_xyz: np.ndarray  # (3,) torso angular velocity from IMU
    com_rel_feet_xy: np.ndarray  # (2,) CoM XY relative to mid-foot support center
    com_vel_xy: np.ndarray  # (2,) CoM horizontal velocity
    com_height_m: float


class K1BalanceController(Protocol):
    """Protocol for AI SAPIENS K1 push-recovery torque controllers."""

    name: str

    def reset(self, model: mujoco.MjModel) -> None: ...

    def compute_torques(self, obs: K1Observation) -> np.ndarray: ...


class FixedPdStandingController:
    """v0 Baseline: fixed joint-space PD impedance around centered standing stance."""

    name = "v0_pd_fixed"

    def __init__(self) -> None:
        self._q_def = np.zeros(23, dtype=np.float64)
        self._kp = np.zeros(23, dtype=np.float64)
        self._kd = np.zeros(23, dtype=np.float64)
        self._tau_lim = np.zeros(23, dtype=np.float64)
        self._jnames: list[str] = []

    def reset(self, model: mujoco.MjModel) -> None:
        self._jnames = []
        for aid in range(model.nu):
            jid = int(model.actuator_trnid[aid, 0])
            jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
            self._jnames.append(jname)
            q0, kp, kd = K1_JOINT_SPECS[jname]
            self._q_def[aid] = q0
            self._kp[aid] = kp
            self._kd[aid] = kd
            self._tau_lim[aid] = float(model.actuator_forcerange[aid, 1])

    def compute_torques(self, obs: K1Observation) -> np.ndarray:
        tau = self._kp * (self._q_def - obs.q_joints) - self._kd * obs.dq_joints
        return np.clip(tau, -self._tau_lim, self._tau_lim)


class DcmAnkleHipController(FixedPdStandingController):
    """v1 Candidate: Capture Point / DCM + IMU Ankle-Hip Push-Recovery Controller."""

    name = "v1_dcm_balance"

    def __init__(self) -> None:
        super().__init__()
        self._idx: dict[str, int] = {}

    def reset(self, model: mujoco.MjModel) -> None:
        super().reset(model)
        self._idx = {name: i for i, name in enumerate(self._jnames)}

    def compute_torques(self, obs: K1Observation) -> np.ndarray:
        # 1. Base impedance posture
        kp = self._kp.copy()
        kd = self._kd.copy()

        # 2. Divergent Component of Motion (Instantaneous Capture Point): xi = x + dx / omega_n
        omega_n = math.sqrt(GRAVITY_MPS2 / max(0.35, obs.com_height_m))
        dcm_x = float(obs.com_rel_feet_xy[0] + obs.com_vel_xy[0] / omega_n)
        dcm_y = float(obs.com_rel_feet_xy[1] + obs.com_vel_xy[1] / omega_n)

        # 3. Ankle strategy (CoP modulation) + Hip/Arm momentum strategy
        # K1 joint axes (+Y pitch, parent=shin, child=foot):
        # Forward push (+dcm_x, +pitch) -> POSITIVE ankle_pitch torque pushes toe down,
        # shifting CoP forward and accelerating CoM backward (-X).
        q_target = self._q_def.copy()
        pitch_rate = float(obs.gyro_xyz[1])
        roll_rate = float(obs.gyro_xyz[0])

        # Ankle strategy: positive ankle_pitch plantarflexes toe down, shifting CoP forward (+X) to brake +dcm_x.
        # Hip uprighting: positive hip_pitch pulls torso upright (-pitch) when leaning forward (+pitch).
        # Arm counter-swing: negative shoulder_pitch swings arms forward/up to generate backward reaction torque.
        ankle_pitch_fb = float(np.clip(0.95 * dcm_x + 0.35 * obs.pitch_rad + 0.08 * pitch_rate, -0.28, 0.28))
        hip_pitch_fb = float(np.clip(0.65 * obs.pitch_rad + 0.14 * pitch_rate + 0.45 * dcm_x, -0.35, 0.35))
        arm_pitch_fb = float(np.clip(-3.20 * dcm_x - 0.35 * pitch_rate, -1.10, 1.10))

        ankle_roll_fb = float(np.clip(-0.80 * dcm_y - 0.25 * obs.roll_rad - 0.05 * roll_rate, -0.20, 0.20))
        hip_roll_fb = float(np.clip(0.60 * obs.roll_rad + 0.10 * roll_rate, -0.25, 0.25))

        for side in ("left", "right"):
            q_target[self._idx[f"{side}_ankle_pitch_joint"]] += ankle_pitch_fb
            q_target[self._idx[f"{side}_hip_pitch_joint"]] += hip_pitch_fb
            q_target[self._idx[f"{side}_shoulder_pitch_joint"]] += arm_pitch_fb
            q_target[self._idx[f"{side}_ankle_roll_joint"]] += ankle_roll_fb
            q_target[self._idx[f"{side}_hip_roll_joint"]] += hip_roll_fb

        tau = kp * (q_target - obs.q_joints) - kd * obs.dq_joints

        # Feedforward ankle CoP torque proportional to DCM error (bounded below saturation)
        tau_ank_ff_x = float(np.clip(180.0 * dcm_x + 18.0 * pitch_rate, -48.0, 48.0))
        tau_ank_ff_y = float(np.clip(-100.0 * dcm_y - 10.0 * roll_rate, -20.0, 20.0))
        for side in ("left", "right"):
            tau[self._idx[f"{side}_ankle_pitch_joint"]] += tau_ank_ff_x
            tau[self._idx[f"{side}_ankle_roll_joint"]] += tau_ank_ff_y

        return np.clip(tau, -self._tau_lim, self._tau_lim)


def make_k1_controller(name: str) -> K1BalanceController:
    if name == "v0_pd_fixed":
        return FixedPdStandingController()
    if name == "v1_dcm_balance":
        return DcmAnkleHipController()
    raise ValueError(f"Unknown Lab 02 K1 controller: {name}")
