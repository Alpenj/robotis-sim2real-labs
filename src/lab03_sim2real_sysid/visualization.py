"""Publication-grade charts for Lab 03 Cross-Platform SysID & ONNX RL comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from lab02_ai_sapiens.config import LOWER_BODY_GROUPS  # noqa: E402


def plot_cross_platform_tornado(sysid_data: dict[str, Any], output_path: Path) -> Path:
    """Render 2-panel Cross-Platform Tornado Sensitivity chart (FFW-SG2 & K1 rev2)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ranking = sysid_data["tornado_ranking"]
    # Plot highest impact at top
    rows = list(reversed(ranking))
    y = np.arange(len(rows))

    labels = [f"[{r['category'].upper()[:4]}] {r['display_name']}" for r in rows]
    ffw_dsr = [r["ffw_delta_sr"] * 100.0 for r in rows]
    k1_dsr = [r["k1_delta_sr"] * 100.0 for r in rows]
    combined = [r["combined_impact_score"] for r in rows]
    cat_colors = ["#2B6CB0" if r["category"] == "solver" else "#C05621" for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.4), sharey=True, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")

    h = 0.36
    bars_f = ax1.barh(y + h / 2, ffw_dsr, height=h, color="#3182CE", alpha=0.92, label="FFW-SG2 (Bimanual T2)")
    bars_k = ax1.barh(y - h / 2, k1_dsr, height=h, color="#DD6B20", alpha=0.92, label="K1 rev2 (Push-Recovery)")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.5, fontweight="medium")
    ax1.set_xlabel("Worst-Case Survival Rate Drop ΔSR (%)", fontsize=10, fontweight="bold")
    ax1.set_title("Per-Platform Survival Drop by Sim-to-Real Gap Axis", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlim(0, 122)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True, fontsize=9)

    for bar, r in zip(bars_f, rows, strict=True):
        val = bar.get_width()
        ax1.text(
            val + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"-{val:.0f}% ({r['ffw_worst_label']})",
            va="center",
            ha="left",
            fontsize=8,
            color="#1A365D",
        )
    for bar, r in zip(bars_k, rows, strict=True):
        val = bar.get_width()
        ax1.text(
            val + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"-{val:.0f}% ({r['k1_worst_label']})",
            va="center",
            ha="left",
            fontsize=8,
            color="#7B341E",
        )

    bars_c = ax2.barh(y, combined, height=0.56, color=cat_colors, alpha=0.9)
    ax2.set_xlabel("Combined Cross-Platform Impact Score (0-1)", fontsize=10, fontweight="bold")
    ax2.set_title("Cross-Platform Dominance Ranking (Solver vs Physical)", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xlim(0, max(0.35, max(combined) * 1.78))
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    for bar, r in zip(bars_c, rows, strict=True):
        val = bar.get_width()
        ax2.text(
            val + 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}  (ΔRoll +{r['ffw_metric_delta']:.1f}°, ΔTilt +{r['k1_metric_delta']:.1f}°)",
            va="center",
            ha="left",
            fontsize=8,
            color="#1A202C",
        )

    from matplotlib.patches import Patch

    ax2.legend(
        handles=[
            Patch(facecolor="#2B6CB0", label="Contact Solver Axis"),
            Patch(facecolor="#C05621", label="Physical Gap Axis"),
        ],
        loc="lower right",
        frameon=True,
        fontsize=9,
    )

    fig.suptitle(
        f"Lab 03 Cross-Platform Tornado Sensitivity (FFW-SG2 + K1 rev2, {sysid_data['episodes_per_case']} Paired CRN Eps/Case)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_rl_vs_model_comparison(rl_data: dict[str, Any], output_path: Path) -> Path:
    """Render 2x2 Viability Map, Dual-Mode Latency Cliff, and Thermal Load dashboard."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dcm_eps = rl_data["dcm_episodes"]
    rl_eps = rl_data["rl_episodes"]
    summary = rl_data["summary"]
    lat = rl_data["latency_sweeps"]

    impulses = sorted({e["impulse_ns"] for e in dcm_eps})
    frictions = sorted({e["floor_friction"] for e in dcm_eps})

    def _grid_arrays(eps: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        surv = np.zeros((len(impulses), len(frictions)), dtype=np.float64)
        tilt = np.zeros((len(impulses), len(frictions)), dtype=np.float64)
        idx_map = {(e["impulse_ns"], e["floor_friction"]): e for e in eps}
        for r_i, imp in enumerate(impulses):
            for c_i, mu in enumerate(frictions):
                ep = idx_map[(imp, mu)]
                surv[r_i, c_i] = 1.0 if ep["success"] else 0.0
                tilt[r_i, c_i] = ep["peak_tilt_deg"]
        return surv, tilt

    dcm_surv, dcm_tilt = _grid_arrays(dcm_eps)
    rl_surv, rl_tilt = _grid_arrays(rl_eps)

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.6))
    fig.patch.set_facecolor("white")

    # (a) & (b) Viability Heatmaps
    for ax, surv, tilt, title in (
        (
            axes[0, 0],
            dcm_surv,
            dcm_tilt,
            f"Model-Based DCM (v1_dcm_balance): {summary['dcm_survived']}/{summary['total_pairs']} ({100*summary['dcm_survived']/summary['total_pairs']:.1f}%)",
        ),
        (
            axes[0, 1],
            rl_surv,
            rl_tilt,
            f"ROBOTIS Official ONNX RL (walk_default): {summary['rl_survived']}/{summary['total_pairs']} ({100*summary['rl_survived']/summary['total_pairs']:.1f}%)",
        ),
    ):
        ax.imshow(surv, cmap="RdYlGn", vmin=-0.15, vmax=1.15, aspect="auto")
        ax.set_xticks(range(len(frictions)))
        ax.set_xticklabels([f"μ={m:.2f}" for m in frictions], fontsize=9)
        ax.set_yticks(range(len(impulses)))
        ax.set_yticklabels([f"{imp:.0f} N·s" for imp in impulses], fontsize=9)
        ax.set_xlabel("True Foot/Floor Contact Friction μ", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Sagittal Torso Impulse J (N·s)", fontsize=9.5, fontweight="bold")
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        for r_i in range(len(impulses)):
            for c_i in range(len(frictions)):
                ok = surv[r_i, c_i] > 0.5
                txt = f"{'PASS' if ok else 'FALL'}\n{tilt[r_i, c_i]:.1f}°"
                ax.text(
                    c_i,
                    r_i,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    fontweight="bold",
                    color="#0B3B1E" if ok else "#5C0A0A",
                )

    # (c) Dual-Mode Latency Cliff
    ax_lat = axes[1, 0]
    for key, label, color, marker, ls in (
        ("dcm_torque_delay", "DCM (Torque-Bus Delay)", "#3182CE", "o", "-"),
        ("rl_torque_delay", "ONNX RL (Torque-Bus Delay)", "#E53E3E", "s", "--"),
        ("rl_position_delay", "ONNX RL (Local-PD Pos-Cmd Delay)", "#2F855A", "^", "-"),
    ):
        xs = [r["delay_ms"] for r in lat[key]]
        ys = [r["peak_tilt_deg"] for r in lat[key]]
        oks = [r["success"] for r in lat[key]]
        ax_lat.plot(xs, ys, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.0, markersize=6)
        for x_v, y_v, ok in zip(xs, ys, oks, strict=True):
            if not ok:
                ax_lat.scatter([x_v], [y_v], color=color, edgecolor="black", s=65, zorder=5, marker="X")

    ax_lat.axhline(42.0, color="#718096", linestyle=":", linewidth=1.3, label="Fall Tilt Limit (42°)")
    ax_lat.set_xlabel("Control Latency (ms)", fontsize=9.5, fontweight="bold")
    ax_lat.set_ylabel("Peak Torso Tilt (deg)", fontsize=9.5, fontweight="bold")
    ax_lat.set_title("Latency Cliff (J=10 N·s, μ=0.65) — X = Fall", fontsize=10.5, fontweight="bold", pad=8)
    ax_lat.grid(True, linestyle="--", alpha=0.35)
    ax_lat.legend(loc="upper left", fontsize=8.5, frameon=True)

    # (d) DYNAMIXEL-Q Thermal Load by Joint Group on representative J=10, mu=0.65
    ax_th = axes[1, 1]
    dcm_ref = next(e for e in dcm_eps if abs(e["impulse_ns"] - 10.0) < 0.1 and abs(e["floor_friction"] - 0.65) < 0.05)
    rl_ref = next(e for e in rl_eps if abs(e["impulse_ns"] - 10.0) < 0.1 and abs(e["floor_friction"] - 0.65) < 0.05)

    gx = np.arange(len(LOWER_BODY_GROUPS))
    w = 0.36
    dcm_vals = [dcm_ref["group_thermal_i2t"][g] for g in LOWER_BODY_GROUPS]
    rl_vals = [rl_ref["group_thermal_i2t"][g] for g in LOWER_BODY_GROUPS]

    b1 = ax_th.bar(gx - w / 2, dcm_vals, width=w, color="#3182CE", label=f"v1_dcm_balance (Total {dcm_ref['total_thermal_i2t']:.0f})")
    b2 = ax_th.bar(gx + w / 2, rl_vals, width=w, color="#2F855A", label=f"rl_walk_onnx (Total {rl_ref['total_thermal_i2t']:.0f})")
    ax_th.set_xticks(gx)
    ax_th.set_xticklabels(LOWER_BODY_GROUPS, fontsize=9)
    ax_th.set_ylim(0, max(dcm_vals + rl_vals) * 1.18)
    ax_th.set_ylabel(r"Thermal Proxy $\int \tau^2 dt$ ($\mathrm{N}^2\cdot\mathrm{m}^2\cdot\mathrm{s}$)", fontsize=9.5, fontweight="bold")
    ax_th.set_title("DYNAMIXEL-Q Thermal Load by Joint Group (J=10 N·s, μ=0.65)", fontsize=10.5, fontweight="bold", pad=8)
    ax_th.grid(axis="y", linestyle="--", alpha=0.35)
    ax_th.legend(loc="upper left", fontsize=8.5, frameon=True)

    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax_th.text(bar.get_x() + bar.get_width() / 2, v + max(dcm_vals) * 0.015, f"{v:.0f}", ha="center", va="bottom", fontsize=7.8)

    fig.suptitle(
        f"Lab 03 K1 rev2: Official ONNX RL vs Model-Based DCM — Paired CRN Verdict: {summary['verdict']} "
        f"(n01={summary['n01_rl_only']}, n10={summary['n10_dcm_only']}, p={summary['p_value']:.2e})",
        fontsize=12,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path
