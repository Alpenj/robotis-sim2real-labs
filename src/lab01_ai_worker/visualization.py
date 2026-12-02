"""Diagnostic plots and Before/After comparison video for Lab 01 (AI Worker)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

from sim2real_core.video import annotate_hud_frame, save_side_by_side_mp4

from .config import BimanualEpisodeResult, BimanualStep, PerturbationTier

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def render_bimanual_comparison_video(
    left_frames: list[np.ndarray],
    left_steps: tuple[BimanualStep, ...],
    left_res: BimanualEpisodeResult,
    right_frames: list[np.ndarray],
    right_steps: tuple[BimanualStep, ...],
    right_res: BimanualEpisodeResult,
    output_path: Path,
) -> Path:
    """Render side-by-side ROBOTIS AI Worker Before vs After MP4 with HUD."""
    def _annotate_seq(frames: list[np.ndarray], steps: tuple[BimanualStep, ...], res: BimanualEpisodeResult, prefix: str) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        badge = "PASS" if res.success else "FAIL"
        color = (34, 160, 82) if res.success else (210, 52, 52)
        for idx, frame in enumerate(frames):
            st = steps[min(idx * 2, len(steps) - 1)] if steps else None
            sub = (
                f"t={st.time_s:4.2f}s | {st.phase:<8} | z={st.box_z_m:4.2f}m | roll={st.box_roll_deg:+5.1f}deg"
                if st
                else ""
            )
            out.append(annotate_hud_frame(frame, f"{prefix}: {res.controller_name} ({res.sample.tier.value})", sub, badge, color))
        return out

    l_ann = _annotate_seq(left_frames, left_steps, left_res, "BEFORE")
    r_ann = _annotate_seq(right_frames, right_steps, right_res, "AFTER")
    return save_side_by_side_mp4(l_ann, r_ann, output_path, fps=25)


def plot_bimanual_diagnostics(
    base_steps: tuple[BimanualStep, ...],
    cand_steps: tuple[BimanualStep, ...],
    base_label: str,
    cand_label: str,
    output_path: Path,
) -> Path:
    """Plot box height, roll tilt, left/right contact force, and torque asymmetry."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=150)

    bt = [s.time_s for s in base_steps]
    ct = [s.time_s for s in cand_steps]

    ax = axes[0, 0]
    ax.plot(bt, [s.box_z_m for s in base_steps], color="#d94848", lw=2, label=base_label)
    ax.plot(ct, [s.box_z_m for s in cand_steps], color="#1f77b4", lw=2, label=cand_label)
    ax.axhline(0.99, color="#2ca02c", ls="--", lw=1.2, label="Target Lift (0.99 m)")
    ax.set_title("Tote Box Height (Z)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Z (m)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(bt, [s.box_roll_deg for s in base_steps], color="#d94848", lw=2, label=base_label)
    ax.plot(ct, [s.box_roll_deg for s in cand_steps], color="#1f77b4", lw=2, label=cand_label)
    ax.axhline(12.0, color="#111111", ls="--", lw=1.0, label="Tilt Limit (±12 deg)")
    ax.axhline(-12.0, color="#111111", ls="--", lw=1.0)
    ax.set_title("Off-Center CoM Box Roll Tilt")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Roll (deg)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot(ct, [s.left_contact_n for s in cand_steps], color="#1f77b4", lw=1.8, label=f"{cand_label} Left Pad")
    ax.plot(ct, [s.right_contact_n for s in cand_steps], color="#f0a202", lw=1.8, label=f"{cand_label} Right Pad")
    ax.plot(bt, [s.left_contact_n for s in base_steps], color="#d94848", ls=":", lw=1.4, label=f"{base_label} Left Pad")
    ax.set_title("Bimanual Pad-to-Tote Contact Force (N)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Contact Force (N)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.plot(bt, [abs(s.left_arm_torque_norm - s.right_arm_torque_norm) for s in base_steps], color="#d94848", lw=1.8, label=base_label)
    ax.plot(ct, [abs(s.left_arm_torque_norm - s.right_arm_torque_norm) for s in cand_steps], color="#1f77b4", lw=1.8, label=cand_label)
    ax.set_title("Left vs Right Arm Torque Asymmetry ||tau_L|| - ||tau_R||")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Asymmetry (N·m)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("ROBOTIS AI Worker (FFW-SG2): Off-Center CoM Bimanual Diagnostics", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_gauntlet_and_sensitivity(
    suites: dict[str, list[BimanualEpisodeResult]],
    sensitivity_rows: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot T0-T4 success matrix + Sim-to-Real Gap Sensitivity ranking."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    tiers = list(PerturbationTier)
    ctrl_names = list(suites.keys())
    colors = ["#d94848", "#f0a202", "#1f77b4"]
    x = np.arange(len(tiers))
    width = 0.25

    for idx, cname in enumerate(ctrl_names):
        rates, counts = [], []
        for t in tiers:
            sub = [r for r in suites[cname] if r.sample.tier == t]
            succ = sum(1 for r in sub if r.success)
            rates.append(100.0 * succ / max(1, len(sub)))
            counts.append(f"{succ}/{len(sub)}")
        bars = ax1.bar(x + (idx - 1) * width, rates, width=width, label=cname, color=colors[idx % len(colors)])
        for bar, txt in zip(bars, counts, strict=True):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.0, txt, ha="center", va="bottom", fontsize=7.5)

    ax1.set_title("AI Worker (FFW-SG2): Paired CRN Success Rate (T0-T4)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([t.value for t in tiers])
    ax1.set_ylabel("Success Rate (%)")
    ax1.set_ylim(0, 118)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="lower left", fontsize=8.5, framealpha=0.92)

    # Right panel: OAT Sim-to-Real Sensitivity (Max Roll Tilt deg)
    sorted_rows = sorted(sensitivity_rows, key=lambda r: r["max_lifted_roll_deg"])
    labels = [r["factor"] for r in sorted_rows]
    vals = [r["max_lifted_roll_deg"] for r in sorted_rows]
    bar_cols = ["#2ca02c" if r["success"] else "#d94848" for r in sorted_rows]
    y = np.arange(len(labels))
    ax2.barh(y, vals, color=bar_cols, alpha=0.88)
    ax2.axvline(12.0, color="#111111", ls="--", lw=1.1, label="Tilt Failure Limit (12 deg)")
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.5)
    ax2.set_xlabel("Peak Lifted Roll Tilt (deg)")
    ax2.set_title("Sim-to-Real Gap Sensitivity (v0_symmetric OAT Sweep)")
    ax2.grid(axis="x", alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
