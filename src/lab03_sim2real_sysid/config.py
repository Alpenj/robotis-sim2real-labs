"""Immutable schemas for Lab 03 Cross-Platform SysID & ONNX RL comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SolverCone = Literal["elliptic", "pyramidal"]
DelayMode = Literal["torque", "position"]


@dataclass(frozen=True)
class SysIdOverride:
    """Unified MuJoCo solver & physical Sim-to-Real gap overrides for both platforms."""

    label: str
    axis: str
    category: Literal["solver", "physical"]
    cone: SolverCone = "elliptic"
    impratio: float = 5.0
    noslip_iterations: int = 3
    timestep: float = 0.002
    control_delay_ms: int = 0
    friction_scale: float = 1.0
    mass_inertia_scale: float = 1.0
    actuator_gain_scale: float = 1.0


@dataclass(frozen=True)
class SysIdCaseResult:
    """Aggregated outcome for one SysID setting on one platform."""

    platform: Literal["ffw_sg2", "k1_rev2"]
    axis: str
    category: Literal["solver", "physical"]
    label: str
    is_baseline: bool
    total_episodes: int
    successes: int
    success_rate: float
    primary_metric_name: str
    primary_metric_mean: float
    primary_metric_max: float
    failure_modes: dict[str, int]


@dataclass(frozen=True)
class SysIdAxisResult:
    """Cross-platform sensitivity summary for a single solver/physical gap axis."""

    axis: str
    display_name: str
    category: Literal["solver", "physical"]
    ffw_baseline_sr: float
    ffw_worst_sr: float
    ffw_delta_sr: float
    ffw_worst_label: str
    ffw_metric_delta: float
    k1_baseline_sr: float
    k1_worst_sr: float
    k1_delta_sr: float
    k1_worst_label: str
    k1_metric_delta: float
    combined_impact_score: float


@dataclass(frozen=True)
class K1RlEpisodeResult:
    """Graded K1 push-recovery outcome compatible with sim2real_core.crn.PairedEpisodeLike."""

    controller_name: str
    scenario_id: str
    seed_hex: str
    impulse_ns: float
    floor_friction: float
    control_delay_ms: int
    delay_mode: DelayMode
    success: bool
    failure_mode: str
    min_pelvis_z_m: float
    final_pelvis_z_m: float
    peak_pitch_deg: float
    peak_roll_deg: float
    peak_tilt_deg: float
    final_pelvis_x_m: float
    peak_torque_ratio: float
    total_thermal_i2t: float
    group_thermal_i2t: dict[str, float]
    group_peak_torque_pct: dict[str, float]
    duration_s: float

    @property
    def safety_violation_count(self) -> int:
        return 0 if self.success else 1


@dataclass(frozen=True)
class K1RlComparisonSummary:
    """Top-level summary of Paired CRN comparison between v1_dcm_balance and rl_walk_onnx."""

    total_pairs: int
    dcm_survived: int
    rl_survived: int
    n01_rl_only: int
    n10_dcm_only: int
    p_value: float
    verdict: str
    safety_regression: bool
    dcm_mean_i2t_survived: float
    rl_mean_i2t_survived: float
