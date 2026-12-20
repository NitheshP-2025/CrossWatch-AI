"""Power-based pilot planner for before/after near-miss rates (Poisson, equal exposure per period).

sessions per period T = (z_{a/2} + z_b)^2 * (l1 + l2) / (l1 - l2)^2, with l = near-misses per session.
Usage: python -m src.pilot_planner --baseline 8 --reduction 0.5   ->  6 sessions per period
"""
from __future__ import annotations
import argparse
import math
from statistics import NormalDist


def sessions_needed(baseline_rate: float, reduction: float, alpha: float = 0.05, power: float = 0.8) -> int:
    n = NormalDist()
    z = n.inv_cdf(1 - alpha / 2) + n.inv_cdf(power)
    l1, l2 = baseline_rate, baseline_rate * (1 - reduction)
    return math.ceil(z * z * (l1 + l2) / (l1 - l2) ** 2)


def rate_ratio_ci(c_before: int, e_before: float, c_after: int, e_after: float, alpha: float = 0.05):
    """Rate ratio (after/before) with a log-normal CI. Counts must be > 0."""
    rr = (c_after / e_after) / (c_before / e_before)
    se = math.sqrt(1 / c_before + 1 / c_after)
    z = NormalDist().inv_cdf(1 - alpha / 2)
    return rr, rr * math.exp(-z * se), rr * math.exp(z * se)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", type=float, required=True, help="near-misses per observation session (e.g. per morning)")
    ap.add_argument("--reduction", type=float, required=True, help="effect to detect, e.g. 0.5 for 50%% fewer")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--power", type=float, default=0.8)
    a = ap.parse_args()
    n = sessions_needed(a.baseline, a.reduction, a.alpha, a.power)
    print(f"Needs {n} sessions BEFORE and {n} sessions AFTER the fix (alpha={a.alpha}, power={a.power}).")
    print("Assumes Poisson counts and similar exposure per session; re-check the baseline rate from your first week of video.")
