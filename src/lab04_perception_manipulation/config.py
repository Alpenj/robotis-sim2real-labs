"""Immutable configuration dataclasses for Lab 04 RGB-D Perception & Manipulation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Literal

PerceptionFaultType = Literal["none", "camera_blackout", "heavy_occlusion", "grasp_slip"]


class PerceptionTier(str, Enum):
    """Five-tier CRN perturbation ladder for perception-to-manipulation verification."""

    T0 = "T0"  # Nominal clean scene
    T1 = "T1"  # Moderate SE(3) pose & +-20 deg yaw variation
    T2 = "T2"  # Domain randomization (non-blue color, lighting, clutter distractors)
    T3 = "T3"  # Partial occlusion + heavier depth noise/dropout + +-22 deg yaw
    T4 = "T4"  # Manipulation-aware fault injection (camera blackout / grasp slip)


@dataclass(frozen=True)
class DistractorSpec:
    """Clutter or partial-occlusion distractor object on the workbench."""

    name: str
    pos_xyz: tuple[float, float, float]
    size_xyz: tuple[float, float, float]
    yaw_rad: float
    rgba: tuple[float, float, float, float]
    shape: Literal["box", "cylinder"] = "box"


@dataclass(frozen=True)
class PerceptionPerturbation:
    """Deterministic per-episode visual, geometric, and physical perturbation."""

    tier: PerceptionTier
    episode_idx: int
    seed_hex: str
    box_pos_offset_m: tuple[float, float] = (0.0, 0.0)
    box_yaw_rad: float = 0.0
    box_rgba: tuple[float, float, float, float] = (0.16, 0.52, 0.80, 1.0)
    table_rgba: tuple[float, float, float, float] = (0.26, 0.29, 0.34, 1.0)
    light_scale: float = 1.0
    distractors: tuple[DistractorSpec, ...] = ()
    rgb_noise_std: float = 3.0
    depth_noise_std_m: float = 0.002
    depth_dropout_prob: float = 0.01
    target_place_xy: tuple[float, float] = (0.50, 0.0)
    fault_type: PerceptionFaultType = "none"
    fault_onset_s: float | None = None

    def with_updates(self, **kwargs: Any) -> PerceptionPerturbation:
        """Return an immutable copy with updated fields."""
        return replace(self, **kwargs)


@dataclass(frozen=True)
class Pose6DEstimate:
    """Estimated 6D object pose and confidence diagnostics from unprivileged RGB-D."""

    pos_xyz: tuple[float, float, float]
    yaw_rad: float
    roll_rad: float
    pitch_rad: float
    mask_pixels: int
    valid_points: int
    confidence: float
    fit_rmse_m: float
    inference_ms: float
    valid: bool = True


@dataclass(frozen=True)
class PerceptionSafetyLimits:
    """Episode timing, placement tolerance, and physical safety boundaries."""

    control_dt_s: float = 0.02
    max_episode_s: float = 8.4
    target_lift_z_m: float = 0.96
    place_pos_tol_m: float = 0.055
    place_yaw_tol_deg: float = 20.0
    max_contact_force_n: float = 180.0


@dataclass(frozen=True)
class PerceptionEpisodeMetrics:
    """Quantitative perception and manipulation outcomes for one episode."""

    pre_grasp_pos_err_mm: float
    pre_grasp_yaw_err_deg: float
    pre_grasp_mask_iou: float
    mean_inference_ms: float
    max_box_z_m: float
    final_place_err_mm: float
    final_yaw_err_deg: float
    post_place_verified: bool
    peak_contact_force_n: float
    duration_s: float
    safety_violations: tuple[str, ...] = ()


@dataclass(frozen=True)
class PerceptionEpisodeResult:
    """Single episode outcome implementing PairedEpisodeLike for CRN statistics."""

    controller_name: str
    sample: PerceptionPerturbation
    status: Literal["done", "abort", "timeout"]
    reported_fault: PerceptionFaultType
    success: bool
    failure_mode: str
    metrics: PerceptionEpisodeMetrics

    @property
    def seed_hex(self) -> str:
        return self.sample.seed_hex

    @property
    def safety_violation_count(self) -> int:
        return len(self.metrics.safety_violations)
