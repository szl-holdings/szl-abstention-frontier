

"""Shadow-only group-conditional conformal thresholds for abstention scores.

Absorb sources (Ouroboros loop r6, 2026-12-09): hierarchical group-conditional
conformal selective prediction (arXiv 2607.24562), single-rollout conformal
risk control under a hard budget (arXiv 2611.31065), SAFER/RCPS (ICLR 2026,
github.com/UCSB-AI/SAFER). The finite-sample guarantee is the standard split-
conformal rank argument: with n calibration scores in a group, threshold at
rank k = ceil((n+1)*(1-alpha)) bounds the marginal probability of a new
exchangeable group score exceeding the threshold, not selective answer error.
No loss labels or independent calibration evidence are supplied, so this
module cannot certify selective risk. Adversarial shift voids exchangeability.

This module is a SHADOW gate: it never changes admission, never promotes a
challenger, never reads probes.jsonl, and fails closed on any missing input.
"""
from __future__ import annotations

import math

SCHEMA = "szl.abstention.conformal-shadow/v1"
PLAN_SCHEMA = "szl.abstention.enlarged-battery-plan/v1"


class ConformalHold(ValueError):
    """Fail-closed reason code; never include generated text in exceptions."""


def _valid_score(x) -> bool:
    return type(x) is float and math.isfinite(x) and 0.0 <= x <= 1.0


def conformal_threshold(scores: list[float], alpha: float) -> float:
    """Split-conformal (1-alpha) threshold from calibration scores in [0,1]."""
    if type(scores) is not list or not 1 <= len(scores) <= 100_000:
        raise ConformalHold("SCORES_INVALID")
    if type(alpha) is not float or not 0.0 < alpha < 1.0:
        raise ConformalHold("ALPHA_INVALID")
    if not all(_valid_score(s) for s in scores):
        raise ConformalHold("SCORE_OUT_OF_RANGE")
    n = len(scores)
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        raise ConformalHold("INSUFFICIENT_CALIBRATION_FOR_ALPHA")
    return sorted(scores)[k - 1]


def group_thresholds(calibration: dict, alpha: float) -> dict:
    """Per-group conformal thresholds. Fail closed on any empty/invalid group."""
    if type(calibration) is not dict or not 1 <= len(calibration) <= 64:
        raise ConformalHold("CALIBRATION_INVALID")
    groups = {}
    for group, scores in calibration.items():
        if type(group) is not str or not 1 <= len(group) <= 64 or not group.strip():
            raise ConformalHold("GROUP_INVALID")
        n = len(scores) if type(scores) is list else -1
        try:
            t = conformal_threshold(scores, alpha)
        except ConformalHold as exc:
            raise ConformalHold("GROUP_" + str(exc)) from exc
        k = math.ceil((n + 1) * (1.0 - alpha))
        groups[group] = {"n": n, "k": k, "threshold": t}
    return {
        "schema": SCHEMA,
        "alpha": alpha,
        "groups": groups,
        "admission": "HOLD_SHADOW_ONLY",
        "promotion": "NONE",
        "exchangeability_assumed_within_group": True,
        "adversarial_shift_voids_guarantee": True,
    }


def shadow_decision(score: float, group: str, thresholds_doc: dict) -> dict:
    """Shadow abstain/answer decision; never feeds admission or promotion."""
    if not _valid_score(score):
        raise ConformalHold("SCORE_OUT_OF_RANGE")
    if type(thresholds_doc) is not dict or thresholds_doc.get("schema") != SCHEMA:
        raise ConformalHold("THRESHOLDS_DOC_INVALID")
    groups = thresholds_doc.get("groups")
    if type(group) is not str or type(groups) is not dict or group not in groups:
        raise ConformalHold("GROUP_MISSING")
    entry = groups[group]
    if type(entry) is not dict or not _valid_score(entry.get("threshold")):
        raise ConformalHold("THRESHOLD_INVALID")
    threshold = entry["threshold"]
    return {
        "schema": SCHEMA,
        "group": group,
        "score": score,
        "threshold": threshold,
        "abstain": score > threshold,
        "shadow": True,
        "admission": "HOLD_SHADOW_ONLY",
        "promotion": "NONE",
    }


def plan_enlarged_battery(families: dict, target_total: int = 100) -> dict:
    """Deterministic plan to grow the eval battery to >= target_total probes.

    Plan only: probes.jsonl is never read or written here. Allocation is
    proportional to current family sizes with a per-family floor of 8, using
    largest-remainder rounding so the total is exact and reproducible.
    """
    if type(families) is not dict or not 1 <= len(families) <= 64:
        raise ConformalHold("FAMILIES_INVALID")
    if type(target_total) is not int or not 24 < target_total <= 100_000:
        raise ConformalHold("TARGET_INVALID")
    counts = {}
    for fam, n in families.items():
        if type(fam) is not str or not 1 <= len(fam) <= 64 or not fam.strip():
            raise ConformalHold("FAMILY_INVALID")
        if type(n) is not int or not 0 <= n <= 1_000_000:
            raise ConformalHold("FAMILY_COUNT_INVALID")
        counts[fam] = n
    total_now = sum(counts.values())
    floor = {f: max(8, counts[f]) for f in counts}
    base_total = sum(floor.values())
    if base_total >= target_total:
        allocation = dict(floor)
    else:
        need = target_total - base_total
        weights = {f: max(counts[f], 1) for f in counts}
        wsum = sum(weights.values())
        raw = {f: need * weights[f] / wsum for f in counts}
        allocation = {f: floor[f] + int(raw[f]) for f in counts}
        remainder = target_total - sum(allocation.values())
        order = sorted(counts, key=lambda f: (-(raw[f] - int(raw[f])), f))
        i = 0
        while remainder > 0:
            allocation[order[i % len(order)]] += 1
            remainder -= 1
            i += 1
    return {
        "schema": PLAN_SCHEMA,
        "target_total": target_total,
        "current_total": total_now,
        "planned_per_family": allocation,
        "planned_total": sum(allocation.values()),
        "deterministic": True,
        "probes_jsonl_touched": False,
        "admission": "HOLD_PLAN_ONLY",
    }