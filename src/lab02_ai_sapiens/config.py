"""Official ROBOTIS AI SAPIENS K1 rev2 joint specs and Lab 02 schemas."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# Official ROBOTIS K1 rev2 PD stiffness/damping (sim2real.yaml) around centered standing stance
K1_JOINT_SPECS: dict[str, tuple[float, float, float]] = {
    # joint_name: (default_pos_rad, kp_nm_rad, kd_nms_rad)
    # Centered around K1 keyframe 0 (flat soles, CoM +4.5 mm from mid-foot).
    # Inverted-pendulum critical stiffness per ankle is m*g*h/2 ≈ 127 N*m/rad for 37.55 kg K1.
    "left_hip_pitch_joint": (0.0, 220.0, 18.0),
    "left_hip_roll_joint": (0.0, 200.0, 16.0),
    "left_hip_yaw_joint": (0.0, 140.0, 10.0),
    "left_knee_joint": (0.0, 240.0, 20.0),
    "left_ankle_pitch_joint": (0.0, 180.0, 15.0),
    "left_ankle_roll_joint": (0.0, 160.0, 14.0),
    "right_hip_pitch_joint": (0.0, 220.0, 18.0),
    "right_hip_roll_joint": (0.0, 200.0, 16.0),
    "right_hip_yaw_joint": (0.0, 140.0, 10.0),
    "right_knee_joint": (0.0, 240.0, 20.0),
    "right_ankle_pitch_joint": (0.0, 180.0, 15.0),
    "right_ankle_roll_joint": (0.0, 160.0, 14.0),
    "waist_yaw_joint": (0.0, 160.0, 10.0),
    "left_shoulder_pitch_joint": (0.0, 60.0, 4.0),
    "left_shoulder_roll_joint": (0.0, 60.0, 4.0),
    "left_shoulder_yaw_joint": (0.0, 50.0, 3.0),
    "left_elbow_joint": (0.0, 60.0, 4.0),
    "left_wrist_roll_joint": (0.0, 40.0, 2.0),
    "right_shoulder_pitch_joint": (0.0, 60.0, 4.0),
    "right_shoulder_roll_joint": (0.0, 60.0, 4.0),
    "right_shoulder_yaw_joint": (0.0, 50.0, 3.0),
    "right_elbow_joint": (0.0, 60.0, 4.0),
    "right_wrist_roll_joint": (0.0, 40.0, 2.0),
}

LOWER_BODY_GROUPS = ("hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll")


@dataclass(frozen=True)
class PushScenario:
    """Deterministic push-recovery test point for AI SAPIENS K1."""

    scenario_id: str
    seed_hex: str
    impulse_ns: float  # External torso impulse magnitude (N*s over 0.10 s)
    push_axis: Literal["sagittal", "lateral"] = "sagittal"
    floor_friction: float = 0.80
    control_delay_ms: int = 0
    solver_cone: Literal["elliptic", "pyramidal"] = "elliptic"
    push_start_s: float = 0.60
    push_duration_s: float = 0.10


@dataclass(frozen=True)
class K1StepTelemetry:
    """Single control-tick telemetry for AI SAPIENS K1."""

    time_s: float
    pelvis_z_m: float
    pitch_deg: float
    roll_deg: float
    dcm_err_x_m: float
    dcm_err_y_m: float
    max_torque_ratio: float


@dataclass(frozen=True)
class K1EpisodeMetrics:
    """Aggregated push-recovery, DCM margin, and DYNAMIXEL-Q thermal metrics."""

    min_pelvis_z_m: float
    final_pelvis_z_m: float
    peak_pitch_deg: float
    peak_roll_deg: float
    peak_dcm_err_m: float
    peak_torque_ratio: float
    group_thermal_i2t: dict[str, float]  # integral(tau^2 dt) in N^2*m^2*s
    group_peak_torque_pct: dict[str, float]
    total_thermal_i2t: float
    duration_s: float


@dataclass(frozen=True)
class K1EpisodeResult:
    """Graded push-recovery outcome compatible with sim2real_core.crn.PairedEpisodeLike."""

    controller_name: str
    scenario: PushScenario
    success: bool
    failure_mode: str
    metrics: K1EpisodeMetrics

    @property
    def seed_hex(self) -> str:
        return self.scenario.seed_hex

    @property
    def safety_violation_count(self) -> int:
        return 0 if self.success else 1
