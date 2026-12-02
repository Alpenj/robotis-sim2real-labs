"""CLI entry point for Lab 02: ROBOTIS AI SAPIENS K1 Push-Recovery Viability Lab."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from sim2real_core.crn import compare_paired_results, derive_crn_rng

from .config import PushScenario
from .controllers import make_k1_controller
from .gauntlet import (
    build_viability_grid_scenarios,
    run_k1_episode,
    run_k1_preflight,
    run_latency_cliff_sweep,
    run_viability_grid,
    save_k1_results,
)
from .visualization import (
    plot_dcm_and_thermal_diagnostics,
    plot_viability_and_latency,
    render_k1_comparison_video,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lab 02: ROBOTIS AI SAPIENS K1 Viability Lab")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results/lab02")
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    preflight = run_k1_preflight()
    (out_dir / "preflight.json").write_text(json.dumps(asdict(preflight), indent=2), encoding="utf-8")
    if not preflight.passed:
        sys.stderr.write("Lab 02 K1 preflight audit failed.\n")
        return 1

    impulses = (4.0, 6.0, 8.0, 10.0, 12.0, 14.0)
    frictions = (0.35, 0.50, 0.65, 0.80, 1.00)
    scenarios = build_viability_grid_scenarios(impulses, frictions, master_seed=args.seed)

    base_grid = run_viability_grid("v0_pd_fixed", scenarios)
    cand_grid = run_viability_grid("v1_dcm_balance", scenarios)
    save_k1_results(base_grid, out_dir / "v0_pd_fixed_grid.json")
    save_k1_results(cand_grid, out_dir / "v1_dcm_balance_grid.json")

    verdict = compare_paired_results(base_grid, cand_grid)
    (out_dir / "comparison.json").write_text(json.dumps(asdict(verdict), indent=2), encoding="utf-8")

    base_lat = run_latency_cliff_sweep("v0_pd_fixed")
    cand_lat = run_latency_cliff_sweep("v1_dcm_balance")
    (out_dir / "latency_sweep.json").write_text(
        json.dumps({"v0_pd_fixed": base_lat, "v1_dcm_balance": cand_lat}, indent=2),
        encoding="utf-8",
    )

    plot_viability_and_latency(
        base_grid, cand_grid, impulses, frictions, base_lat, cand_lat, out_dir / "viability_and_latency.png"
    )

    # Pick the clearest paired discordant scenario (v0 fell, v1 recovered) for Before/After MP4
    demo_sc = next(
        (b.scenario for b, c in zip(base_grid, cand_grid, strict=True) if (not b.success and c.success)),
        PushScenario("demo", derive_crn_rng("lab02", "demo", 0)[1], impulse_ns=14.0, floor_friction=0.65),
    )
    b_res, b_steps, b_frames = run_k1_episode(make_k1_controller("v0_pd_fixed"), demo_sc, record_frames=True)
    c_res, c_steps, c_frames = run_k1_episode(make_k1_controller("v1_dcm_balance"), demo_sc, record_frames=True)

    plot_dcm_and_thermal_diagnostics(b_steps, c_steps, b_res, c_res, out_dir / "dcm_and_thermal.png")
    render_k1_comparison_video(
        b_frames, b_steps, b_res, c_frames, c_steps, c_res, out_dir / "comparison_k1_push_before_after.mp4"
    )

    sys.stdout.write(
        json.dumps(
            {
                "verdict": asdict(verdict),
                "demo_scenario": demo_sc.scenario_id,
                "v0_survived": verdict.baseline_successes,
                "v1_survived": verdict.candidate_successes,
            },
            indent=2,
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
