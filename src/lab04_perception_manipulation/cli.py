"""CLI entry point for Lab 04: ROBOTIS FFW-SG2 RGB-D Perception & Manipulation Gauntlet."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from PIL import Image

from sim2real_core.crn import compare_paired_results
from sim2real_core.video import annotate_hud_frame, save_side_by_side_mp4

from .config import PerceptionSafetyLimits, PerceptionTier
from .controllers import make_perception_controller
from .gauntlet import (
    run_perception_episode,
    run_perception_preflight,
    run_perception_suite,
    save_perception_suite_json,
)
from .perception import default_onnx_model_path
from .perturbations import sample_perception_perturbation
from .visualization import plot_perception_and_latency, plot_pick_and_place_gauntlet


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Lab 04 FFW-SG2 RGB-D Perception & Manipulation benchmark.")
    parser.add_argument("--episodes-per-tier", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results/lab04"))
    parser.add_argument("--onnx-model", type=Path, default=None)
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = args.onnx_model or default_onnx_model_path()
    limits = PerceptionSafetyLimits()

    preflight = run_perception_preflight(limits=limits)
    (out_dir / "preflight.json").write_text(json.dumps(asdict(preflight), indent=2), encoding="utf-8")
    if not preflight.passed:
        raise RuntimeError(f"Lab 04 preflight failed: {preflight.checks}")

    names = ("v0_color_openloop", "v1_onnx_pose_single_shot", "v2_visual_servoing_aware")
    suites = {}
    for name in names:
        res_list = run_perception_suite(
            controller_name=name,
            episodes_per_tier=args.episodes_per_tier,
            master_seed=args.seed,
            onnx_path=onnx_path,
            limits=limits,
        )
        suites[name] = res_list
        save_perception_suite_json(res_list, out_dir / f"{name}_suite.json")

    verdicts = {
        "v1_vs_v0": compare_paired_results(suites["v0_color_openloop"], suites["v1_onnx_pose_single_shot"]),
        "v2_vs_v0": compare_paired_results(suites["v0_color_openloop"], suites["v2_visual_servoing_aware"]),
        "v2_vs_v1": compare_paired_results(suites["v1_onnx_pose_single_shot"], suites["v2_visual_servoing_aware"]),
    }
    (out_dir / "comparisons.json").write_text(
        json.dumps({k: asdict(v) for k, v in verdicts.items()}, indent=2),
        encoding="utf-8",
    )

    # Render charts
    eval_json = out_dir / "perception_eval.json"
    if eval_json.exists():
        eval_report = json.loads(eval_json.read_text(encoding="utf-8"))
        plot_perception_and_latency(
            eval_report,
            out_dir / "qualitative_test_samples.npz",
            out_dir / "perception_6dpose_and_latency.png",
        )
    plot_pick_and_place_gauntlet(suites, verdicts, out_dir / "gauntlet_pick_and_place.png")

    # Side-by-side Before/After comparison video on T3 occluded DR episode
    demo_sample = sample_perception_perturbation(PerceptionTier.T3, 0, master_seed=args.seed)
    res_b, _, frames_b = run_perception_episode(
        make_perception_controller("v0_color_openloop", onnx_path=onnx_path),
        demo_sample,
        limits=limits,
        record_frames=True,
    )
    res_c, _, frames_c = run_perception_episode(
        make_perception_controller("v2_visual_servoing_aware", onnx_path=onnx_path),
        demo_sample,
        limits=limits,
        record_frames=True,
    )
    ann_b = [
        annotate_hud_frame(
            f,
            "BEFORE: v0 Color Baseline (T3 Occluded DR)",
            f"Err: {res_b.metrics.final_place_err_mm:.0f}mm | Yaw: {res_b.metrics.final_yaw_err_deg:.1f}deg",
            "FAIL" if not res_b.success else "PASS",
            (220, 38, 38) if not res_b.success else (22, 163, 74),
        )
        for f in frames_b
    ]
    ann_c = [
        annotate_hud_frame(
            f,
            "AFTER: v2 ONNX 6D Pose + Visual Servo",
            f"Err: {res_c.metrics.final_place_err_mm:.1f}mm | Yaw: {res_c.metrics.final_yaw_err_deg:.1f}deg | Verified",
            "PASS" if res_c.success else "FAIL",
            (22, 163, 74) if res_c.success else (220, 38, 38),
        )
        for f in frames_c
    ]
    mp4_path = out_dir / "comparison_ffw_perception_before_after.mp4"
    save_side_by_side_mp4(ann_b, ann_c, mp4_path, fps=16)
    if ann_b and ann_c:
        import numpy as np

        mid_b = ann_b[min(len(ann_b) - 1, int(len(ann_b) * 0.72))]
        mid_c = ann_c[min(len(ann_c) - 1, int(len(ann_c) * 0.72))]
        divider = np.full((mid_b.shape[0], 4, 3), 38, dtype=np.uint8)
        Image.fromarray(np.concatenate([mid_b, divider, mid_c], axis=1)).save(out_dir / "video_frame_preview.png")

    print("Lab 04 completed:", {k: (v.baseline_successes, v.candidate_successes, v.verdict, round(v.p_value, 6)) for k, v in verdicts.items()})


if __name__ == "__main__":
    main()
