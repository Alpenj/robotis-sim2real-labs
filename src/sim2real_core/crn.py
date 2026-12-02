"""Deterministic HMAC-CRN seeding and paired Exact McNemar statistical verdicts."""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.stats import binomtest


class PairedEpisodeLike(Protocol):
    """Minimal protocol required by paired CRN statistical comparison."""

    @property
    def controller_name(self) -> str: ...

    @property
    def seed_hex(self) -> str: ...

    @property
    def success(self) -> bool: ...

    @property
    def safety_violation_count(self) -> int: ...


@dataclass(frozen=True)
class ComparisonVerdict:
    """Paired Common Random Numbers statistical comparison with safety veto."""

    baseline_name: str
    candidate_name: str
    total_pairs: int
    baseline_successes: int
    candidate_successes: int
    n01_candidate_only: int
    n10_baseline_only: int
    p_value: float
    verdict: str
    safety_regression: bool


def derive_crn_rng(
    namespace: str,
    tier: str,
    episode_idx: int,
    master_seed: int = 42,
    crn_secret: str = "robotis-sim2real-labs-crn-v1",
) -> tuple[np.random.Generator, str]:
    """Derive a deterministic RNG and 16-char hex digest via HMAC-SHA256."""
    msg = f"{namespace}:{tier}:{episode_idx}:{master_seed}".encode("utf-8")
    digest = hmac.new(crn_secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    return np.random.default_rng(int(digest[:16], 16)), digest[:16]


def compare_paired_results(
    baseline: list[PairedEpisodeLike],
    candidate: list[PairedEpisodeLike],
    alpha: float = 0.025,
    min_discordant: int = 6,
) -> ComparisonVerdict:
    """Compare two CRN-paired suites via one-sided exact McNemar test + safety veto."""
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("Paired suites must be non-empty and have equal length.")

    n01 = 0
    n10 = 0
    base_safety = 0
    cand_safety = 0

    for b, c in zip(baseline, candidate, strict=True):
        if b.seed_hex != c.seed_hex:
            raise ValueError(f"CRN seed mismatch: {b.seed_hex} != {c.seed_hex}")
        if not b.success and c.success:
            n01 += 1
        elif b.success and not c.success:
            n10 += 1
        base_safety += b.safety_violation_count
        cand_safety += c.safety_violation_count

    discordant = n01 + n10
    p_val = 1.0 if discordant == 0 else float(binomtest(n01, discordant, 0.5, alternative="greater").pvalue)
    safety_regression = cand_safety > base_safety

    if safety_regression:
        verdict = "WORSE_SAFETY_VETO"
    elif discordant >= min_discordant and n01 > n10 and p_val < alpha:
        verdict = "BETTER"
    elif (
        discordant >= min_discordant
        and n10 > n01
        and float(binomtest(n10, discordant, 0.5, alternative="greater").pvalue) < alpha
    ):
        verdict = "WORSE"
    else:
        verdict = "INDISTINGUISHABLE"

    return ComparisonVerdict(
        baseline_name=baseline[0].controller_name,
        candidate_name=candidate[0].controller_name,
        total_pairs=len(baseline),
        baseline_successes=sum(1 for r in baseline if r.success),
        candidate_successes=sum(1 for r in candidate if r.success),
        n01_candidate_only=n01,
        n10_baseline_only=n10,
        p_value=p_val,
        verdict=verdict,
        safety_regression=safety_regression,
    )
