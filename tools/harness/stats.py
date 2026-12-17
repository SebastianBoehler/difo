"""Statistical comparison and paired ABBA/BAAB bootstrap analysis."""

from __future__ import annotations

import math

import numpy as np


def paired_abba_compare(
    baseline_ms: list[float],
    candidate_ms: list[float],
    *,
    seed: int = 0,
    bootstrap_reps: int = 4000,
) -> dict:
    """Compare paired baseline vs candidate runs using log-time ratios and 95% bootstrap CI.

    Decision rule:
    - ratio = exp(median(log(cand / base))) = geometric-style ratio (< 1 means speedup).
    - CI_high < 0.98  -> "ACCEPT" (statistically credible speedup >= 2%)
    - CI_low > 1.02   -> "REGRESS" (statistically credible regression > 2%)
    - CI_high <= 1.02 -> "NO_REGRESSION"
    - Otherwise       -> "INCONCLUSIVE"
    """
    b = np.asarray(baseline_ms, dtype=float)
    c = np.asarray(candidate_ms, dtype=float)
    if b.ndim != 1 or b.shape != c.shape or b.size < 4:
        raise ValueError("Expected matching sample arrays of length >= 4")
    if not np.all(np.isfinite([b, c])) or np.any(b <= 0) or np.any(c <= 0):
        raise ValueError("Timings must be finite and positive")
    log_ratios = np.log(c / b)
    med_ratio = float(math.exp(float(np.median(log_ratios))))
    mean_ratio = float(math.exp(float(np.mean(log_ratios))))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(log_ratios), size=(bootstrap_reps, len(log_ratios)))
    boot_medians = np.exp(np.median(log_ratios[idx], axis=1))
    ci_low, ci_high = (float(v) for v in np.percentile(boot_medians, [2.5, 97.5]))
    if ci_high < 0.98:
        verdict = "ACCEPT"
    elif ci_low > 1.02:
        verdict = "REGRESS"
    elif ci_high <= 1.02:
        verdict = "NO_REGRESSION"
    else:
        verdict = "INCONCLUSIVE"
    return {
        "n_blocks": len(log_ratios),
        "ratio": med_ratio,
        "mean_ratio": mean_ratio,
        "speedup": 1.0 / med_ratio,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "verdict": verdict,
    }


def interleave_schedule(n_blocks: int, seed: int = 2026) -> list[tuple[int, str]]:
    """Return randomized ABBA/BAAB schedule of length ``n_blocks`` pairs."""
    rng = np.random.default_rng(seed)
    schedule = []
    for block in range(n_blocks):
        if rng.integers(0, 2) == 0:
            order = ("A", "B", "B", "A")
        else:
            order = ("B", "A", "A", "B")
        for label in order:
            schedule.append((block, label))
    return schedule
