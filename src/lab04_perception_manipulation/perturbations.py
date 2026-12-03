"""Deterministic CRN perturbation sampler for Lab 04 Perception & Manipulation."""

from __future__ import annotations

import math

import numpy as np

from sim2real_core.crn import derive_crn_rng

from .config import (
    DistractorSpec,
    PerceptionFaultType,
    PerceptionPerturbation,
    PerceptionTier,
)

TABLE_TOP_Z = 0.80
DEFAULT_PLACE_XY = (0.50, 0.0)

# Diverse non-blue industrial tote colors for domain randomization (breaks naive blue thresholding)
DR_BOX_COLORS: tuple[tuple[float, float, float, float], ...] = (
    (0.76, 0.34, 0.16, 1.0),  # Industrial terracotta/orange
    (0.24, 0.56, 0.34, 1.0),  # Logistics olive green
    (0.58, 0.52, 0.24, 1.0),  # Muted ochre/yellow
    (0.50, 0.48, 0.52, 1.0),  # Neutral industrial gray
    (0.62, 0.22, 0.38, 1.0),  # Deep burgundy
    (0.20, 0.50, 0.54, 1.0),  # Dark teal
)

DR_TABLE_COLORS: tuple[tuple[float, float, float, float], ...] = (
    (0.24, 0.27, 0.32, 1.0),
    (0.36, 0.33, 0.29, 1.0),
    (0.19, 0.24, 0.28, 1.0),
    (0.32, 0.35, 0.36, 1.0),
)


def _sample_clutter_distractors(
    rng: np.random.Generator,
    box_xy: tuple[float, float],
    count: int,
    include_occluder: bool,
) -> tuple[DistractorSpec, ...]:
    """Place non-colliding clutter and optional partial occluder on the workbench."""
    specs: list[DistractorSpec] = []
    bx, by = box_xy

    if include_occluder:
        # Place a short slender bar/pillar on the camera-facing side of the tote to create
        # genuine partial occlusion (~15-30% of pixels) without colliding with the arms or tote.
        occ_y_side = -1.0 if float(rng.random()) < 0.5 else 1.0
        occ_x = bx - 0.145
        occ_y = by + occ_y_side * float(rng.uniform(0.02, 0.06))
        occ_h = float(rng.uniform(0.085, 0.115))
        specs.append(
            DistractorSpec(
                name="occluder_0",
                pos_xyz=(occ_x, occ_y, TABLE_TOP_Z + occ_h),
                size_xyz=(0.028, 0.038, occ_h),
                yaw_rad=float(rng.uniform(-0.3, 0.3)),
                rgba=(
                    float(rng.uniform(0.18, 0.72)),
                    float(rng.uniform(0.22, 0.65)),
                    float(rng.uniform(0.25, 0.80)),
                    1.0,
                ),
                shape="box",
            )
        )

    # Background / flank clutter boxes well outside the pick & place corridor
    candidate_slots = [
        (0.62, -0.30),
        (0.60, 0.34),
        (0.32, -0.34),
        (0.34, 0.36),
        (0.64, 0.02),
    ]
    perm = rng.permutation(len(candidate_slots))
    for i in range(min(count, len(candidate_slots))):
        sx, sy = candidate_slots[int(perm[i])]
        jx = sx + float(rng.uniform(-0.025, 0.025))
        jy = sy + float(rng.uniform(-0.03, 0.03))
        if math.hypot(jx - bx, jy - by) < 0.22:
            continue
        hz = float(rng.uniform(0.035, 0.065))
        # Include blue-ish distractors so naive color thresholders get fooled!
        if i == 0:
            rgba = (0.14, 0.48, 0.84, 1.0)
        else:
            rgba = (
                float(rng.uniform(0.15, 0.78)),
                float(rng.uniform(0.18, 0.72)),
                float(rng.uniform(0.20, 0.82)),
                1.0,
            )
        specs.append(
            DistractorSpec(
                name=f"clutter_{i}",
                pos_xyz=(jx, jy, TABLE_TOP_Z + hz),
                size_xyz=(float(rng.uniform(0.03, 0.055)), float(rng.uniform(0.03, 0.055)), hz),
                yaw_rad=float(rng.uniform(-0.8, 0.8)),
                rgba=rgba,
                shape="cylinder" if i % 2 == 1 else "box",
            )
        )

    return tuple(specs)


def sample_perception_perturbation(
    tier: PerceptionTier,
    episode_idx: int,
    master_seed: int = 42,
) -> PerceptionPerturbation:
    """Sample a deterministic CRN perturbation for Lab 04 tiers T0-T4."""
    rng, seed_hex = derive_crn_rng("lab04_perception_manipulation", tier.value, episode_idx, master_seed)

    if tier == PerceptionTier.T0:
        return PerceptionPerturbation(
            tier=tier,
            episode_idx=episode_idx,
            seed_hex=seed_hex,
            box_pos_offset_m=(float(rng.uniform(-0.015, 0.015)), float(rng.uniform(-0.015, 0.015))),
            box_yaw_rad=math.radians(float(rng.uniform(-4.0, 4.0))),
            rgb_noise_std=2.0,
            depth_noise_std_m=0.0015,
            depth_dropout_prob=0.005,
        )

    if tier == PerceptionTier.T1:
        dx = float(rng.uniform(-0.035, 0.035))
        dy = float(rng.uniform(-0.045, 0.045))
        # Deliberately outside small-angle regime so yaw alignment is required
        sign = -1.0 if episode_idx % 2 == 0 else 1.0
        yaw_deg = sign * float(rng.uniform(13.0, 22.0))
        return PerceptionPerturbation(
            tier=tier,
            episode_idx=episode_idx,
            seed_hex=seed_hex,
            box_pos_offset_m=(dx, dy),
            box_yaw_rad=math.radians(yaw_deg),
            rgb_noise_std=4.0,
            depth_noise_std_m=0.0025,
            depth_dropout_prob=0.02,
        )

    if tier == PerceptionTier.T2:
        dx = float(rng.uniform(-0.035, 0.035))
        dy = float(rng.uniform(-0.045, 0.045))
        sign = -1.0 if episode_idx % 2 == 0 else 1.0
        yaw_deg = sign * float(rng.uniform(10.0, 21.0))
        box_rgba = DR_BOX_COLORS[int(rng.integers(0, len(DR_BOX_COLORS)))]
        table_rgba = DR_TABLE_COLORS[int(rng.integers(0, len(DR_TABLE_COLORS)))]
        bx, by = 0.41 + dx, -0.04 + dy
        distractors = _sample_clutter_distractors(rng, (bx, by), count=3, include_occluder=False)
        return PerceptionPerturbation(
            tier=tier,
            episode_idx=episode_idx,
            seed_hex=seed_hex,
            box_pos_offset_m=(dx, dy),
            box_yaw_rad=math.radians(yaw_deg),
            box_rgba=box_rgba,
            table_rgba=table_rgba,
            light_scale=float(rng.uniform(0.70, 1.30)),
            distractors=distractors,
            rgb_noise_std=7.0,
            depth_noise_std_m=0.0035,
            depth_dropout_prob=0.035,
        )

    if tier == PerceptionTier.T3:
        dx = float(rng.uniform(-0.03, 0.03))
        dy = float(rng.uniform(-0.04, 0.04))
        sign = -1.0 if episode_idx % 2 == 0 else 1.0
        yaw_deg = sign * float(rng.uniform(12.0, 22.0))
        box_rgba = DR_BOX_COLORS[int(rng.integers(0, len(DR_BOX_COLORS)))]
        table_rgba = DR_TABLE_COLORS[int(rng.integers(0, len(DR_TABLE_COLORS)))]
        bx, by = 0.41 + dx, -0.04 + dy
        distractors = _sample_clutter_distractors(rng, (bx, by), count=3, include_occluder=True)
        return PerceptionPerturbation(
            tier=tier,
            episode_idx=episode_idx,
            seed_hex=seed_hex,
            box_pos_offset_m=(dx, dy),
            box_yaw_rad=math.radians(yaw_deg),
            box_rgba=box_rgba,
            table_rgba=table_rgba,
            light_scale=float(rng.uniform(0.68, 1.32)),
            distractors=distractors,
            rgb_noise_std=10.0,
            depth_noise_std_m=0.005,
            depth_dropout_prob=0.07,
        )

    # T4: Fault injection (3 faulted + 3 clean-DR episodes to test precision & zero false positives)
    dx = float(rng.uniform(-0.03, 0.03))
    dy = float(rng.uniform(-0.04, 0.04))
    sign = -1.0 if episode_idx % 2 == 0 else 1.0
    yaw_deg = sign * float(rng.uniform(10.0, 20.0))
    box_rgba = DR_BOX_COLORS[int(rng.integers(0, len(DR_BOX_COLORS)))]
    table_rgba = DR_TABLE_COLORS[int(rng.integers(0, len(DR_TABLE_COLORS)))]
    bx, by = 0.44 + dx, -0.07 + dy
    distractors = _sample_clutter_distractors(rng, (bx, by), count=2, include_occluder=False)

    fault_type: PerceptionFaultType = "none"
    fault_onset_s: float | None = None
    if episode_idx in (0, 1):
        fault_type = "camera_blackout"
        fault_onset_s = 0.0
    elif episode_idx == 2:
        fault_type = "grasp_slip"
        fault_onset_s = 3.1

    return PerceptionPerturbation(
        tier=tier,
        episode_idx=episode_idx,
        seed_hex=seed_hex,
        box_pos_offset_m=(dx, dy),
        box_yaw_rad=math.radians(yaw_deg),
        box_rgba=box_rgba,
        table_rgba=table_rgba,
        light_scale=float(rng.uniform(0.75, 1.25)),
        distractors=distractors,
        rgb_noise_std=6.0,
        depth_noise_std_m=0.0035,
        depth_dropout_prob=0.03,
        fault_type=fault_type,
        fault_onset_s=fault_onset_s,
    )
