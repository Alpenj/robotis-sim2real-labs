"""Viability map heatmaps, DYNAMIXEL-Q thermal diagnostics, and K1 push-recovery video."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

from sim2real_core.video import annotate_hud_frame, save_side_by_side_mp4

from .config import LOWER_BODY_GROUPS, K1EpisodeResult, K1StepTelemetry

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def render_k1_comparison_video(
    left_frames: list[np.ndarray],
    left_steps: tuple[K1StepTelemetry, ...],
    left_res: K1EpisodeResult,
    right_frames: list[np.ndarray],
    right_steps: tuple[K1StepTelemetry, ...],
    right_res: K1EpisodeResult,
    output_path: Path,
) -> Path:
    """Compose side-by-side ROBOTIS AI SAPIENS K1 push-recovery comparison MP4."""
    def _ann(frames: list[np.ndarray], steps: tuple[K1StepTelemetry, ...], res: K1EpisodeResult, tag: str) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        badge = "RECOVERED" if res.success else "FELL"
        color = (34, 160, 82) if res.success else (210, 52, 52)
        for idx, frame in enumerate(frames):
            st = steps[min(idx * 2, len(steps) - 1)] if steps else None
            sub = (
                f"t={st.time_s:4.2f}s | z={st.pelvis_z_m:4.2f}m | pitch={st.pitch_deg:+5.1f}deg | DCM={st.dcm_err_x_m*100:+4.1f}cm"
                if st
                else ""
            )
            title = f"{tag}: {res.controller_name} (J={res.scenario.impulse_ns:.0f}N*s, mu={res.scenario.floor_friction:.2f})"
            out.append(annotate_hud_frame(frame, title, sub, badge, color))
        return out

    return save_side_by_side_mp4(
        _ann(left_frames, left_steps, left_res, "BEFORE"),
        _ann(right_frames, right_steps, right_res, "AFTER"),
        output_path,
        fps=25,
    )


def plot_viability_and_latency(
    base_grid: list[K1EpisodeResult],
    cand_grid: list[K1EpisodeResult],
    impulses: tuple[float, ...],
    frictions: tuple[float, ...],
    base_latency: list[dict[str, Any]],
    cand_latency: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Render side-by-side 2D Push-Recovery Viability Maps + Actuator Latency Cliff."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=150)

    def _to_matrix(results: list[K1EpisodeResult]) -> np.ndarray:
        mat = np.zeros((len(impulses), len(frictions)), dtype=np.float64)
        for r in results:
            i = impulses.index(r.scenario.impulse_ns)
            j = frictions.index(r.scenario.floor_friction)
            mat[i, j] = 1.0 if r.success else 0.0
        return mat

    for ax, grid, title in (
        (axes[0], base_grid, f"v0_pd_fixed ({sum(r.success for r in base_grid)}/{len(base_grid)})"),
        (axes[1], cand_grid, f"v1_dcm_balance ({sum(r.success for r in cand_grid)}/{len(cand_grid)})"),
    ):
        mat = _to_matrix(grid)
        ax.imshow(mat, origin="lower", cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks(range(len(frictions)))
        ax.set_xticklabels([f"{m:.2f}" for m in frictions])
        ax.set_yticks(range(len(impulses)))
        ax.set_yticklabels([f"{j:.0f}" for j in impulses])
        ax.set_xlabel("Floor Friction (mu)")
        ax.set_ylabel("Torso Push Impulse (N·s)")
        ax.set_title(title)
        for r in grid:
            i = impulses.index(r.scenario.impulse_ns)
            j = frictions.index(r.scenario.floor_friction)
            lbl = f"OK\n{r.metrics.peak_pitch_deg:.0f}°" if r.success else "FALL"
            ax.text(j, i, lbl, ha="center", va="center", fontsize=8, fontweight="bold", color="#111111")

    ax = axes[2]
    delays = [r["delay_ms"] for r in cand_latency]
    ax.plot(delays, [r["peak_pitch_deg"] for r in base_latency], "o-", color="#d94848", lw=2, label="v0_pd_fixed")
    ax.plot(delays, [r["peak_pitch_deg"] for r in cand_latency], "s-", color="#1f77b4", lw=2, label="v1_dcm_balance")
    ax.axhline(42.0, color="#111111", ls="--", lw=1.1, label="Fall Threshold (42 deg)")
    ax.set_title("Actuator Latency Cliff (J=10 N·s, mu=0.65)")
    ax.set_xlabel("Control Latency (ms)")
    ax.set_ylabel("Peak Torso Pitch (deg)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("ROBOTIS AI SAPIENS (K1 rev2): Push-Recovery Viability Kernel & Latency Sensitivity", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_dcm_and_thermal_diagnostics(
    base_steps: tuple[K1StepTelemetry, ...],
    cand_steps: tuple[K1StepTelemetry, ...],
    base_res: K1EpisodeResult,
    cand_res: K1EpisodeResult,
    output_path: Path,
) -> Path:
    """Plot pelvis height, DCM error, torso pitch, and DYNAMIXEL-Q thermal load I2t."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=150)

    bt = [s.time_s for s in base_steps]
    ct = [s.time_s for s in cand_steps]
    p0, p1 = base_res.scenario.push_start_s, base_res.scenario.push_start_s + base_res.scenario.push_duration_s

    ax = axes[0, 0]
    ax.plot(bt, [s.pelvis_z_m for s in base_steps], color="#d94848", lw=2, label="v0_pd_fixed")
    ax.plot(ct, [s.pelvis_z_m for s in cand_steps], color="#1f77b4", lw=2, label="v1_dcm_balance")
    ax.axhline(0.56, color="#111111", ls="--", lw=1.1, label="Fall Height (0.56 m)")
    ax.axvspan(p0, p1, color="#ff9800", alpha=0.25, label="Torso Push")
    ax.set_title("Pelvis Height (Z)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Z (m)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(bt, [s.dcm_err_x_m * 100.0 for s in base_steps], color="#d94848", lw=2, label="v0_pd_fixed")
    ax.plot(ct, [s.dcm_err_x_m * 100.0 for s in cand_steps], color="#1f77b4", lw=2, label="v1_dcm_balance")
    ax.axvspan(p0, p1, color="#ff9800", alpha=0.25)
    ax.set_title("Sagittal Capture Point / DCM Error (xi_x)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("DCM Error (cm)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot(bt, [s.pitch_deg for s in base_steps], color="#d94848", lw=2, label="v0_pd_fixed")
    ax.plot(ct, [s.pitch_deg for s in cand_steps], color="#1f77b4", lw=2, label="v1_dcm_balance")
    ax.axhline(42.0, color="#111111", ls="--", lw=1.0)
    ax.axhline(-42.0, color="#111111", ls="--", lw=1.0)
    ax.axvspan(p0, p1, color="#ff9800", alpha=0.25)
    ax.set_title("Torso Pitch Angle")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Pitch (deg)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    x = np.arange(len(LOWER_BODY_GROUPS))
    w = 0.36
    b_i2t = [base_res.metrics.group_thermal_i2t[g] for g in LOWER_BODY_GROUPS]
    c_i2t = [cand_res.metrics.group_thermal_i2t[g] for g in LOWER_BODY_GROUPS]
    ax.bar(x - w / 2, b_i2t, width=w, color="#d94848", alpha=0.85, label="v0_pd_fixed")
    ax.bar(x + w / 2, c_i2t, width=w, color="#1f77b4", alpha=0.85, label="v1_dcm_balance")
    ax.set_xticks(x)
    ax.set_xticklabels(LOWER_BODY_GROUPS, fontsize=8.5)
    ax.set_title("DYNAMIXEL-Q Thermal Load Proxy integral(tau^2 dt)")
    ax.set_ylabel("N^2·m^2·s")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle(
        f"ROBOTIS AI SAPIENS (K1 rev2): Push Diagnostics (J={base_res.scenario.impulse_ns:.0f} N·s, mu={base_res.scenario.floor_friction:.2f})",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
