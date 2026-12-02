"""CLI entrypoint for Lab 03: Cross-Platform SysID & ONNX RL vs Model-Based Benchmark."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from PIL import Image

from lab01_ai_worker.gauntlet import run_preflight as run_ffw_preflight
from lab02_ai_sapiens.config import PushScenario
from lab02_ai_sapiens.gauntlet import run_k1_preflight
from sim2real_core.crn import derive_crn_rng
from sim2real_core.video import save_side_by_side_mp4

from .onnx_policy import K1OnnxWalkController
from .rl_vs_model import run_k1_unified_episode, run_rl_vs_model_benchmark
from .sysid_runners import run_cross_platform_sysid_study
from .visualization import plot_cross_platform_tornado, plot_rl_vs_model_comparison


def run_lab03_preflight() -> dict[str, Any]:
    """Audit FFW-SG2, K1 rev2, and official ROBOTIS ONNX walk_default policy readiness."""
    ffw_pf = run_ffw_preflight()
    k1_pf = run_k1_preflight()
    ctrl = K1OnnxWalkController()
    spec = ctrl.spec
    _, h = derive_crn_rng("lab03_preflight", "rl_stand", 0, master_seed=42)
    rl_nom, _ = run_k1_unified_episode(
        "rl_walk_onnx",
        PushScenario("preflight_rl_stand", h, impulse_ns=0.0, floor_friction=0.80),
        delay_mode="position",
    )
    checks = [
        {"name": "ffw_sg2_preflight", "passed": ffw_pf.passed},
        {"name": "k1_rev2_preflight", "passed": k1_pf.passed},
        {"name": "onnx_io_shape_390_to_23", "passed": spec.obs_dim == 390 and spec.act_dim == 23},
        {"name": "onnx_rl_zero_push_stand", "passed": rl_nom.success, "peak_tilt_deg": rl_nom.peak_tilt_deg},
    ]
    return {"passed": all(bool(c["passed"]) for c in checks), "checks": checks}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lab 03: Cross-Platform SysID & ONNX RL Benchmark")
    parser.add_argument("--episodes-per-case", type=int, default=6, help="Paired CRN episodes per SysID setting")
    parser.add_argument("--seed", type=int, default=42, help="Master CRN seed")
    parser.add_argument("--output-dir", type=Path, default=Path("results/lab03"), help="Output directory")
    parser.add_argument("--skip-video", action="store_true", help="Skip MP4 rendering")
    args = parser.parse_args(argv)

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[Lab 03] 1/4 Running preflight audit (FFW-SG2 + K1 rev2 + ONNX RL)...")
    pf = run_lab03_preflight()
    (out_dir / "preflight.json").write_text(json.dumps(pf, indent=2), encoding="utf-8")
    if not pf["passed"]:
        raise RuntimeError(f"Lab 03 preflight failed: {pf}")
    print("  Preflight PASSED:", pf["checks"])

    print(f"[Lab 03] 2/4 Running Cross-Platform 8-Axis SysID Study ({args.episodes_per_case} eps/case)...")
    sysid_data = run_cross_platform_sysid_study(episodes_per_case=args.episodes_per_case, master_seed=args.seed)
    (out_dir / "cross_platform_sysid.json").write_text(json.dumps(sysid_data, indent=2), encoding="utf-8")
    plot_cross_platform_tornado(sysid_data, out_dir / "cross_platform_tornado.png")
    print("  Top 3 Cross-Platform Dominance Axes:")
    for r in sysid_data["tornado_ranking"][:3]:
        print(
            f"    - {r['display_name']}: impact={r['combined_impact_score']:.3f} "
            f"(FFW ΔSR=-{r['ffw_delta_sr']*100:.0f}%, K1 ΔSR=-{r['k1_delta_sr']*100:.0f}%)"
        )

    print("[Lab 03] 3/4 Running Paired CRN K1 ONNX RL vs Model-Based DCM Benchmark...")
    rl_data = run_rl_vs_model_benchmark(master_seed=args.seed)
    (out_dir / "rl_vs_model_comparison.json").write_text(json.dumps(rl_data, indent=2), encoding="utf-8")
    plot_rl_vs_model_comparison(rl_data, out_dir / "rl_vs_model_viability_latency.png")
    s = rl_data["summary"]
    print(
        f"  Viability: DCM={s['dcm_survived']}/{s['total_pairs']} vs RL={s['rl_survived']}/{s['total_pairs']} | "
        f"Verdict={s['verdict']} (n01={s['n01_rl_only']}, n10={s['n10_dcm_only']}, p={s['p_value']:.2e})"
    )

    if not args.skip_video:
        print("[Lab 03] 4/4 Rendering Before/After side-by-side MP4 (J=18 N*s, mu=0.65)...")
        _, h = derive_crn_rng("lab03_video", "J18_mu65", 0, master_seed=args.seed)
        demo_sc = PushScenario("demo_J18_mu65", h, impulse_ns=18.0, floor_friction=0.65)
        dcm_res, dcm_frames = run_k1_unified_episode(
            "v1_dcm_balance", demo_sc, delay_mode="torque", record_frames=True
        )
        rl_res, rl_frames = run_k1_unified_episode(
            "rl_walk_onnx", demo_sc, delay_mode="position", record_frames=True
        )
        mp4_path = save_side_by_side_mp4(
            dcm_frames,
            rl_frames,
            out_dir / "comparison_k1_dcm_vs_rl_onnx.mp4",
            fps=25,
        )
        # Save a post-fall snapshot PNG showing DCM collapse vs RL recovery side-by-side
        if dcm_frames and rl_frames:
            l_idx = len(dcm_frames) - 1
            r_idx = min(len(rl_frames) - 1, l_idx)
            import numpy as np

            divider = np.full((dcm_frames[l_idx].shape[0], 4, 3), 38, dtype=np.uint8)
            snap = np.concatenate([dcm_frames[l_idx], divider, rl_frames[r_idx]], axis=1)
            Image.fromarray(snap).save(out_dir / "video_frame_preview.png")
        print(
            f"  Saved {mp4_path} | DCM={dcm_res.failure_mode} (tilt={dcm_res.peak_tilt_deg}°) "
            f"vs RL={rl_res.failure_mode} (tilt={rl_res.peak_tilt_deg}°, x={rl_res.final_pelvis_x_m:+.2f}m)"
        )

    print("[Lab 03] Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
