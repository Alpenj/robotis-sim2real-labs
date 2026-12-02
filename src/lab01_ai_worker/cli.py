"""CLI entry point for Lab 01: ROBOTIS AI Worker (FFW-SG2) Sim2Real Benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from sim2real_core.crn import compare_paired_results

from .config import PerturbationTier
from .controllers import make_bimanual_controller
from .gauntlet import (
    run_bimanual_episode,
    run_bimanual_suite,
    run_gap_sensitivity_sweep,
    run_preflight,
    save_results_json,
)
from .perturbations import sample_bimanual_perturbation
from .visualization import (
    plot_bimanual_diagnostics,
    plot_gauntlet_and_sensitivity,
    render_bimanual_comparison_video,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lab 01: ROBOTIS AI Worker FFW-SG2 Sim2Real Lab")
    parser.add_argument("--episodes-per-tier", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--demo-episode", type=int, default=0)
    parser.add_argument("--output-dir", default="results/lab01")
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    preflight = run_preflight()
    (out_dir / "preflight.json").write_text(json.dumps(asdict(preflight), indent=2), encoding="utf-8")
    if not preflight.passed:
        sys.stderr.write("Lab 01 preflight audit failed.\n")
        return 1

    suites = {}
    for cname in ("v0_symmetric", "v1_load_balanced", "v2_fault_aware"):
        res = run_bimanual_suite(cname, episodes_per_tier=args.episodes_per_tier, master_seed=args.seed)
        suites[cname] = res
        save_results_json(res, out_dir / f"{cname}_suite.json")

    comparisons = {
        "v0_vs_v1": asdict(compare_paired_results(suites["v0_symmetric"], suites["v1_load_balanced"])),
        "v0_vs_v2": asdict(compare_paired_results(suites["v0_symmetric"], suites["v2_fault_aware"])),
        "v1_vs_v2": asdict(compare_paired_results(suites["v1_load_balanced"], suites["v2_fault_aware"])),
    }
    (out_dir / "comparisons.json").write_text(json.dumps(comparisons, indent=2), encoding="utf-8")

    sensitivity = run_gap_sensitivity_sweep("v0_symmetric")
    (out_dir / "sensitivity.json").write_text(json.dumps(sensitivity, indent=2), encoding="utf-8")
    plot_gauntlet_and_sensitivity(suites, sensitivity, out_dir / "gauntlet_and_sensitivity.png")

    demo_sample = sample_bimanual_perturbation(PerturbationTier.T2, args.demo_episode, master_seed=args.seed)
    b_res, b_steps, b_frames = run_bimanual_episode(
        make_bimanual_controller("v0_symmetric"), demo_sample, record_frames=True
    )
    c_res, c_steps, c_frames = run_bimanual_episode(
        make_bimanual_controller("v2_fault_aware"), demo_sample, record_frames=True
    )
    plot_bimanual_diagnostics(b_steps, c_steps, "v0_symmetric", "v2_fault_aware", out_dir / "bimanual_diagnostics.png")
    render_bimanual_comparison_video(
        b_frames, b_steps, b_res, c_frames, c_steps, c_res, out_dir / "comparison_ffw_t2_before_after.mp4"
    )

    sys.stdout.write(json.dumps({"comparisons": comparisons, "sensitivity": sensitivity}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
