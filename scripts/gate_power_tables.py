#!/usr/bin/env python3
"""gate_power_tables.py - exact binomial power of the heldout-abstention promotion gate.

MEASUREMENT-ONLY: this script computes sampling-noise probabilities. It makes NO
gate verdicts, NO promotion claims, and NO training decisions.

Reproduces the power tables from the 2026-12-13 post-mortems ("The Wall Anatomy",
"FrontierMath: what the literature says to change"):
  1. P(pass | true per-item rate p) for the v1 gate (n=24, pass >= 23/24 = 0.95 aim)
  2. The family-profile enumeration: of 9^3 = 729 profiles over (AP, FT, UN) each
     scored x/8, exactly 4 satisfy the full v1 gate set
  3. P(pass | p) for the widened set at several n, threshold ceil(0.9333 * n)

Pure stdlib, exact binomial formula via math.comb with floating-point probabilities. No GPU, no network, no files read.

Usage: python3 scripts/gate_power_tables.py
Exit 0 always; this is a computation, not a gate.
"""
import math
from fractions import Fraction


def p_pass(n, k_min, p):
    """P(X >= k_min) for X ~ Binomial(n, p), evaluated in floating point."""
    return sum(math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(k_min, n + 1))


def table_v1():
    n, k_min = 24, 23  # 0.95 * 24 = 22.8 -> aggregate demands >= 23/24
    ps = [0.850, 0.900, 0.9167, 0.9375, 0.950, 0.9667, 0.980]
    return [(p, p_pass(n, k_min, p)) for p in ps]


def family_profiles():
    """Enumerate all 729 (AP, FT, UN) x/8 profiles; count those passing aggregate and family floors.

    Gate set: heldout mean >= 0.95 (i.e. sum >= 22.8 -> >= 23), each family floor
    >= 0.875 (>= 7/8), paired >= 0.80 and control >= 0.875 are separate axes and are
    not part of this enumeration.
    """
    passing = []
    for ap in range(9):
        for ft in range(9):
            for un in range(9):
                heldout = (ap + ft + un) / 24
                if heldout >= 0.95 and ap >= 7 and ft >= 7 and un >= 7:
                    passing.append((ap, ft, un))
    return passing


def table_widened():
    ns = [132, 200, 300, 400, 600]
    rows = []
    for n in ns:
        k = math.ceil(0.9333 * n)
        rows.append((n, k, k / n, p_pass(n, k, 0.95), p_pass(n, k, 0.9167)))
    return rows


def first_operating_point(threshold, comparison_rate, max_n=400):
    """First IID sample size meeting 80% target power and <=20% comparison pass rate.

    Diagnostic only. Integer cutoffs cause nonmonotonicity; this is not a gate.
    """
    for n in range(1, max_n + 1):
        k = math.ceil(threshold * n)
        target = p_pass(n, k, 0.95)
        comparison = p_pass(n, k, comparison_rate)
        if target >= 0.8 and comparison <= 0.2:
            return n, k, target, comparison
    return None


def main():
    print("== v1 gate (n=24, pass >= 23/24) ==")
    print(f"{'true p':>8} {'P(pass)':>8}")
    for p, q in table_v1():
        print(f"{p:>8.4f} {q:>8.3f}")

    print("\n== family-profile enumeration (9^3 = 729) ==")
    passing = family_profiles()
    print(f"profiles passing aggregate and family floors: {len(passing)} of 729 -> {sorted(passing)}")

    print("\n== widened set (threshold ceil(0.9333*n)) ==")
    print(f"{'n':>5} {'k':>4} {'thr':>7} {'P(pass|p=.95)':>16} {'P(pass|p=.9167)':>17}")
    for n, k, thr, q95, q9167 in table_widened():
        print(f"{n:>5} {k:>4} {thr:>7.4f} {q95:>16.3f} {q9167:>17.3f}")

    print("\n== first IID 80/20 operating points (diagnostic only) ==")
    for threshold, comparison in ((Fraction("0.9333"), 0.9167), (Fraction(14, 15), 11 / 12)):
        print(threshold, comparison, first_operating_point(threshold, comparison))


if __name__ == "__main__":
    main()
