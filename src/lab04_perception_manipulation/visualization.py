"""Publication-grade visual figures for Lab 04 Perception, 6D Pose, ONNX Latency, and Pick-and-Place."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sim2real_core.crn import ComparisonVerdict

from .config import PerceptionEpisodeResult, PerceptionTier


def plot_perception_and_latency(
    eval_report: dict[str, Any],
    qual_npz_path: Path,
    out_path: Path,
) -> None:
    """Create 2x2 diagnostic sheet: mIoU/6D-Pose ablation, ONNX latency, and qualitative RGB-D masks."""
    ev = eval_report["held_out_test_eval"]
    lat = eval_report["latency_benchmark"]

    fig = plt.figure(figsize=(14.6, 8.8), dpi=170)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.08, 1.0], hspace=0.40, wspace=0.34)

    # Panel A: Held-out Test Segmentation mIoU & Valid Detection Rate
    ax_a = fig.add_subplot(gs[0, 0])
    labels = ["Color\nBaseline", "ONNX FP32\n(UNet)", "ONNX INT8\n(QDQ)"]
    mious = [
        ev["color_centroid_baseline"]["miou"] * 100.0,
        ev["onnx_fp32_6dpose"]["miou"] * 100.0,
        ev["onnx_int8_6dpose"]["miou"] * 100.0,
    ]
    occ_mious = [
        ev["color_centroid_baseline"]["occluded_miou"] * 100.0,
        ev["onnx_fp32_6dpose"]["occluded_miou"] * 100.0,
        ev["onnx_int8_6dpose"]["occluded_miou"] * 100.0,
    ]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax_a.bar(x - w / 2, mious, w, label="All Held-Out Test", color="#2563eb")
    b2 = ax_a.bar(x + w / 2, occ_mious, w, label="Occluded Subset", color="#0ea5e9")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_a.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(labels, fontsize=8.5)
    ax_a.set_ylim(0, 124)
    ax_a.set_ylabel("Segmentation mIoU (%)")
    ax_a.set_title("Held-Out RGB-D Segmentation (n=80)", fontsize=9.8, fontweight="bold", pad=8)
    ax_a.legend(fontsize=7.6, loc="upper left", framealpha=0.92)
    ax_a.grid(axis="y", alpha=0.3)

    # Panel B: 6D Pose Translation Error Ablation (Viewpoint Bias Elimination)
    ax_b = fig.add_subplot(gs[0, 1])
    pose_labels = ["Color +\nCentroid", "ONNX Mask +\nRaw Centroid", "ONNX FP32 +\n6D Surface Fit", "ONNX INT8 +\n6D Surface Fit"]
    raw_color_err = float(ev["color_centroid_baseline"]["pos_err_mean_mm"])
    pose_errs_true = [
        raw_color_err,
        float(ev["onnx_fp32_6dpose"].get("raw_depth_centroid_err_mm", 73.0)),
        float(ev["onnx_fp32_6dpose"]["pos_err_mean_mm"]),
        float(ev["onnx_int8_6dpose"]["pos_err_mean_mm"]),
    ]
    pose_errs_plot = [min(125.0, v) for v in pose_errs_true]
    colors = ["#ef4444", "#f59e0b", "#10b981", "#059669"]
    bars_b = ax_b.bar(np.arange(len(pose_labels)), pose_errs_plot, width=0.55, color=colors)
    for bar, plot_v, true_v in zip(bars_b, pose_errs_plot, pose_errs_true, strict=True):
        lbl_v = f"{true_v:.1f} mm\n(clipped)" if true_v > 125.0 else f"{true_v:.1f} mm"
        ax_b.text(bar.get_x() + bar.get_width() / 2, plot_v + 2.5, lbl_v, ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax_b.set_xticks(np.arange(len(pose_labels)))
    ax_b.set_xticklabels(pose_labels, fontsize=7.6)
    ax_b.set_ylim(0, 152)
    ax_b.set_ylabel("Mean 3D Position Error (mm)")
    ax_b.set_title("6D Pose Bias Elimination", fontsize=9.8, fontweight="bold", pad=8)
    ax_b.grid(axis="y", alpha=0.3)

    # Panel C: ONNX Runtime Inference Latency & Model Size
    ax_c = fig.add_subplot(gs[0, 2])
    l_labels = ["PyTorch\nFP32 (1T)", "ORT FP32\n(1T)", "ORT INT8\n(1T)", "ORT FP32\n(4T)", "ORT INT8\n(4T)"]
    l_ms = [
        lat["pytorch_fp32_1t"]["mean_ms"],
        lat["ort_fp32_1t"]["mean_ms"],
        lat["ort_int8_1t"]["mean_ms"],
        lat["ort_fp32_4t"]["mean_ms"],
        lat["ort_int8_4t"]["mean_ms"],
    ]
    l_fps = [
        lat["pytorch_fp32_1t"]["fps"],
        lat["ort_fp32_1t"]["fps"],
        lat["ort_int8_1t"]["fps"],
        lat["ort_fp32_4t"]["fps"],
        lat["ort_int8_4t"]["fps"],
    ]
    bars_c = ax_c.bar(np.arange(len(l_labels)), l_ms, width=0.55, color=["#64748b", "#2563eb", "#0d9488", "#1d4ed8", "#0f766e"])
    for bar, ms, fps in zip(bars_c, l_ms, l_fps, strict=True):
        ax_c.text(bar.get_x() + bar.get_width() / 2, ms + max(l_ms) * 0.03, f"{ms:.2f}ms\n({fps:.0f}fps)", ha="center", va="bottom", fontsize=7.4)
    ax_c.set_xticks(np.arange(len(l_labels)))
    ax_c.set_xticklabels(l_labels, fontsize=7.6)
    ax_c.set_ylim(0, max(l_ms) * 1.32)
    ax_c.set_ylabel("Inference Latency (ms / frame)")
    ax_c.set_title(
        f"CPU Latency ({lat['fp32_size_kb']}KB -> {lat['int8_size_kb']}KB INT8)",
        fontsize=9.5,
        fontweight="bold",
        pad=8,
    )
    ax_c.grid(axis="y", alpha=0.3)

    # Bottom row: 3 Qualitative Held-Out Test Samples (RGB + ONNX Mask Overlay)
    if qual_npz_path.exists():
        q = np.load(qual_npz_path, allow_pickle=False)
        for col in range(min(3, q["rgbs"].shape[0])):
            ax_q = fig.add_subplot(gs[1, col])
            rgb = q["rgbs"][col].astype(np.float32)
            om = q["onnx_masks"][col] > 0
            gt = q["gt_masks"][col] > 0
            vis = rgb.copy()
            # Green = True Positive, Red = False Positive, Yellow = False Negative
            tp = om & gt
            fp = om & (~gt)
            fn = (~om) & gt
            vis[tp] = 0.50 * vis[tp] + 0.50 * np.array([34, 211, 102])
            vis[fp] = 0.45 * vis[fp] + 0.55 * np.array([239, 68, 68])
            vis[fn] = 0.45 * vis[fn] + 0.55 * np.array([250, 204, 21])
            ax_q.imshow(np.clip(vis, 0, 255).astype(np.uint8))
            ax_q.set_title(str(q["labels"][col]), fontsize=8.8)
            ax_q.axis("off")

    fig.suptitle(
        "Lab 04: ROBOTIS AI Worker (FFW-SG2) RGB-D Segmentation, 6D Pose & ONNX Optimization",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_pick_and_place_gauntlet(
    suites: dict[str, list[PerceptionEpisodeResult]],
    verdicts: dict[str, ComparisonVerdict],
    out_path: Path,
) -> None:
    """Plot T0-T4 Paired CRN Pick-and-Place success rates and placement accuracy."""
    tiers = [t.value for t in PerceptionTier]
    names = list(suites.keys())
    palette = ["#94a3b8", "#3b82f6", "#10b981"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8), dpi=170)
    x = np.arange(len(tiers))
    w = 0.25

    for i, name in enumerate(names):
        res_list = suites[name]
        rates = []
        for t in PerceptionTier:
            sub = [r for r in res_list if r.sample.tier == t]
            rates.append(100.0 * sum(1 for r in sub if r.success) / max(1, len(sub)))
        tot = sum(1 for r in res_list if r.success)
        lbl = f"{name} ({tot}/{len(res_list)})"
        bars = ax1.bar(x + (i - 1) * w, rates, w, label=lbl, color=palette[i % len(palette)])
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(["T0\nNominal", "T1\nYaw ±22°", "T2\nDR+Clutter", "T3\nOccluded", "T4\nFaults"], fontsize=8.5)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Episode Success Rate (%)")
    v_str = ""
    if "v2_vs_v0" in verdicts:
        v = verdicts["v2_vs_v0"]
        v_str = f" | v2 vs v0: {v.verdict} (p={v.p_value:.2e})"
    ax1.set_title(f"Paired CRN Pick-and-Place Success{v_str}", fontsize=9.8, fontweight="bold")
    ax1.legend(fontsize=8, loc="lower left")
    ax1.grid(axis="y", alpha=0.3)

    # Panel 2: Non-fault T0-T3 Placement Error (mm) & Yaw Error (deg)
    pl_means, pl_stds, yaw_means = [], [], []
    for name in names:
        nf = [r for r in suites[name] if r.sample.fault_type == "none"]
        pl = [min(250.0, r.metrics.final_place_err_mm) for r in nf]
        yw = [r.metrics.final_yaw_err_deg for r in nf]
        pl_means.append(float(np.mean(pl)))
        pl_stds.append(float(np.std(pl)))
        yaw_means.append(float(np.mean(yw)))

    xp = np.arange(len(names))
    bars2 = ax2.bar(xp, pl_means, yerr=pl_stds, capsize=4, width=0.45, color=palette[: len(names)], alpha=0.9)
    ax2.axhline(55.0, color="#ef4444", linestyle="--", linewidth=1.2, label="Tolerance (55 mm)")
    top_y = max(m + s for m, s in zip(pl_means, pl_stds, strict=True))
    ax2.set_ylim(0, max(110.0, top_y * 1.24))
    for bar, pm, ps, ym in zip(bars2, pl_means, pl_stds, yaw_means, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            pm + ps + 3.0,
            f"{pm:.1f}±{ps:.1f}mm\n(yaw {ym:.1f}°)",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax2.set_xticks(xp)
    ax2.set_xticklabels(["v0 Color\nOpen-Loop", "v1 ONNX\nSingle-Shot", "v2 Visual Servo\n+ Aware"], fontsize=8.5)
    ax2.set_ylabel("Final Place Position Error (mm)")
    ax2.set_title("T0-T3 Final Placement Precision (Lower is Better)", fontsize=9.8, fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
