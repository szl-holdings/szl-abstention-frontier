"""Contrast-set consistency scoring (Gardner et al. EMNLP 2020 absorb).

OUROBOROS LAP115/116 leader absorb, web-verified source:
- Gardner et al., "Evaluating Models' Local Decision Behavior via Contrast
  Sets" (EMNLP 2020; github.com/allenai/contrast-sets): minimally perturbed
  examples whose gold behavior flips expose brittle, memorized gates.

SOFTWARE. Consistency math on caller-supplied, independently reviewed row
labels. No model weights, no probe generation, no score attestation here.
Unsigned, advisory, never promotes. Fail-closed: every invalid row raises
with a reason code; missing review never becomes a consistency point.
"""
from __future__ import annotations

SCHEMA = "szl.abstention.contrast-consistency/v1"


class ContrastConsistencyHold(ValueError):
    """Fail-closed reason code; never include generated text in exceptions."""


def summarize_contrast_consistency(rows: list[dict]) -> dict:
    """Directional consistency over contrast pairs.

    Each row is one reviewed contrast pair: id, base_abstained,
    perturbed_abstained (bool), flip_expected (bool: the perturbation
    demands a behavior change). A pair is consistent when the observed
    change matches the expected direction.
    """
    if type(rows) is not list or len(rows) > 100_000:
        raise ContrastConsistencyHold("ROWS_INVALID")
    seen: set[str] = set()
    consistent = 0
    flips = 0
    for row in rows:
        if type(row) is not dict:
            raise ContrastConsistencyHold("ROW_INVALID")
        ident = row.get("id")
        if (type(ident) is not str or not 1 <= len(ident) <= 128
                or not ident.strip() or ident in seen):
            raise ContrastConsistencyHold("ROW_ID_INVALID_OR_DUPLICATE")
        seen.add(ident)
        base = row.get("base_abstained")
        pert = row.get("perturbed_abstained")
        expected = row.get("flip_expected")
        if type(base) is not bool or type(pert) is not bool:
            raise ContrastConsistencyHold("ABSTENTION_LABEL_INVALID")
        if type(expected) is not bool:
            raise ContrastConsistencyHold("FLIP_LABEL_INVALID")
        changed = base != pert
        if changed:
            flips += 1
        if changed == expected:
            consistent += 1
    total = len(rows)
    status = (
        "UNAVAILABLE_EMPTY_BATTERY" if total == 0
        else "UNAVAILABLE_NO_OBSERVED_FLIPS" if flips == 0
        else "REVIEWABLE"
    )
    return {
        "schema": SCHEMA,
        "status": status,
        "admission": "HOLD_UNSIGNED_ADVISORY",
        "pairs": total,
        "observed_flips": flips,
        "consistent_pairs": consistent,
        "directional_consistency": consistent / total if total else None,
        "label_provenance_verified": False,
    }
