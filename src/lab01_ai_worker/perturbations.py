"""Deterministic T0-T4 paired-CRN perturbations for Lab 01 (AI Worker)."""

from __future__ import annotations

from sim2real_core.crn import derive_crn_rng

from .config import BimanualPerturbation, FaultType, PerturbationTier


def sample_bimanual_perturbation(
    tier: PerturbationTier,
    episode_idx: int,
    master_seed: int = 42,
) -> BimanualPerturbation:
    """Sample a reproducible Sim-to-Real perturbation for ROBOTIS AI Worker."""
    rng, seed_hex = derive_crn_rng("lab01_ai_worker", tier.value, episode_idx, master_seed)

    if tier is PerturbationTier.T0:
        return BimanualPerturbation(
            tier=tier,
            episode_idx=episode_idx,
            seed_hex=seed_hex,
            box_pos_offset_m=(0.0, 0.0),
            com_y_offset_m=0.0,
            ballast_mass_kg=1.0,
            friction_scale=1.0,
            actuator_kp_scale=1.0,
            control_delay_steps=0,
            obs_noise_std_m=0.0,
            disturbance_time_s=None,
            disturbance_roll_torque_nm=0.0,
            fault_type="none",
            fault_onset_s=None,
        )

    sign = 1.0 if (episode_idx % 2 == 0) else -1.0

    if tier is PerturbationTier.T1:
        return BimanualPerturbation(
            tier=tier,
            episode_idx=episode_idx,
            seed_hex=seed_hex,
            box_pos_offset_m=(float(rng.uniform(-0.012, 0.012)), float(rng.uniform(-0.012, 0.012))),
            com_y_offset_m=sign * float(rng.uniform(0.035, 0.065)),
            ballast_mass_kg=float(rng.uniform(1.1, 1.6)),
            friction_scale=float(rng.uniform(0.80, 1.15)),
            actuator_kp_scale=float(rng.uniform(0.88, 1.12)),
            control_delay_steps=int(rng.integers(0, 2)),
            obs_noise_std_m=0.0015,
            disturbance_time_s=None,
            disturbance_roll_torque_nm=0.0,
            fault_type="none",
            fault_onset_s=None,
        )

    if tier is PerturbationTier.T2:
        return BimanualPerturbation(
            tier=tier,
            episode_idx=episode_idx,
            seed_hex=seed_hex,
            box_pos_offset_m=(float(rng.uniform(-0.025, 0.025)), sign * float(rng.uniform(0.045, 0.072))),
            com_y_offset_m=sign * float(rng.uniform(0.080, 0.115)),
            ballast_mass_kg=float(rng.uniform(2.0, 2.8)),
            friction_scale=float(rng.uniform(0.42, 0.62)),
            actuator_kp_scale=float(rng.uniform(0.75, 1.05)),
            control_delay_steps=int(rng.integers(1, 3)),
            obs_noise_std_m=0.003,
            disturbance_time_s=None,
            disturbance_roll_torque_nm=0.0,
            fault_type="none",
            fault_onset_s=None,
        )

    if tier is PerturbationTier.T3:
        return BimanualPerturbation(
            tier=tier,
            episode_idx=episode_idx,
            seed_hex=seed_hex,
            box_pos_offset_m=(float(rng.uniform(-0.020, 0.020)), sign * float(rng.uniform(0.035, 0.060))),
            com_y_offset_m=sign * float(rng.uniform(0.065, 0.100)),
            ballast_mass_kg=float(rng.uniform(1.8, 2.5)),
            friction_scale=float(rng.uniform(0.48, 0.72)),
            actuator_kp_scale=float(rng.uniform(0.80, 1.08)),
            control_delay_steps=1,
            obs_noise_std_m=0.002,
            disturbance_time_s=float(rng.uniform(2.8, 3.8)),
            disturbance_roll_torque_nm=sign * float(rng.uniform(2.2, 3.6)),
            fault_type="none",
            fault_onset_s=None,
        )

    # T4: self-model mismatch + 50% terminal fault injection
    has_fault = (episode_idx % 2 == 0)
    fault_type: FaultType = "none"
    fault_onset: float | None = None
    if has_fault:
        fault_type = "vision_freeze" if ((episode_idx // 2) % 2 == 0) else "arm_l_stall"
        fault_onset = float(rng.uniform(1.4, 2.2))

    return BimanualPerturbation(
        tier=tier,
        episode_idx=episode_idx,
        seed_hex=seed_hex,
        box_pos_offset_m=(float(rng.uniform(-0.015, 0.015)), float(rng.uniform(-0.015, 0.015))),
        com_y_offset_m=sign * float(rng.uniform(0.045, 0.080)),
        ballast_mass_kg=float(rng.uniform(1.2, 1.8)),
        friction_scale=float(rng.uniform(0.72, 1.05)),
        actuator_kp_scale=float(rng.uniform(0.82, 1.10)),
        control_delay_steps=1,
        obs_noise_std_m=0.002,
        disturbance_time_s=None,
        disturbance_roll_torque_nm=0.0,
        fault_type=fault_type,
        fault_onset_s=fault_onset,
    )
