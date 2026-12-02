"""Immutable configuration schemas for Lab 01 (ROBOTIS AI Worker FFW-SG2)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

FaultType = Literal["none", "vision_freeze", "arm_l_stall"]


class PerturbationTier(str, Enum):
    """T0-T4 Sim-to-Real perturbation tiers."""

    T0 = "T0"
    T1 = "T1"
    T2 = "T2"
    T3 = "T3"
    T4 = "T4"


@dataclass(frozen=True)
class SolverConfig:
    """MuJoCo contact solver configuration for physics fidelity sweeps."""

    cone: Literal["pyramidal", "elliptic"] = "elliptic"
    impratio: float = 5.0
    noslip_iterations: int = 3


@dataclass(frozen=True)
class SafetyLimits:
    """Task completion and safety thresholds for bimanual box transport."""

    target_lift_z_m: float = 0.99  # >= +11 cm above resting box center (0.88 m)
    hold_duration_s: float = 0.80
    max_roll_deg: float = 12.0  # Keep off-center tote level within 12 deg
    max_contact_force_n: float = 140.0
    max_episode_s: float = 8.5
    control_dt_s: float = 0.02  # 50 Hz


@dataclass(frozen=True)
class BimanualPerturbation:
    """Deterministic paired-CRN perturbation sample for one AI Worker episode."""

    tier: PerturbationTier
    episode_idx: int
    seed_hex: str
    box_pos_offset_m: tuple[float, float]
    com_y_offset_m: float  # Internal ballast shift along Y (+left / -right)
    ballast_mass_kg: float
    friction_scale: float
    actuator_kp_scale: float
    control_delay_steps: int  # 1 step = 20 ms latency
    obs_noise_std_m: float
    disturbance_time_s: float | None
    disturbance_roll_torque_nm: float
    fault_type: FaultType
    fault_onset_s: float | None


@dataclass(frozen=True)
class BimanualStep:
    """Single 50 Hz telemetry sample."""

    time_s: float
    phase: str
    box_z_m: float
    box_roll_deg: float
    left_contact_n: float
    right_contact_n: float
    left_arm_torque_norm: float
    right_arm_torque_norm: float


@dataclass(frozen=True)
class BimanualMetrics:
    """Aggregated physical metrics for one episode."""

    max_box_z_m: float
    final_box_z_m: float
    hold_achieved_s: float
    max_lifted_roll_deg: float
    peak_contact_force_n: float
    mean_torque_asymmetry: float
    duration_s: float
    safety_violations: tuple[str, ...]


@dataclass(frozen=True)
class BimanualEpisodeResult:
    """Graded episode outcome compatible with sim2real_core.crn.PairedEpisodeLike."""

    controller_name: str
    sample: BimanualPerturbation
    status: Literal["done", "abort", "timeout"]
    reported_fault: FaultType
    success: bool
    failure_mode: str
    metrics: BimanualMetrics

    @property
    def seed_hex(self) -> str:
        return self.sample.seed_hex

    @property
    def safety_violation_count(self) -> int:
        return len(self.metrics.safety_violations)
