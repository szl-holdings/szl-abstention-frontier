"""Declarative abstention task registry (lm-evaluation-harness pattern absorb).

OUROBOROS LAP115/116 leader absorb, web-verified sources:
- EleutherAI lm-evaluation-harness task registry (github.com/EleutherAI/lm-evaluation-harness):
  each task is a declarative config (dataset, prompt, metric) in a registry.
- AbstentionBench (arXiv 2506.09038): a unified protocol across abstention datasets.

SOFTWARE. Registry validation only. No model weights are loaded, no probe
files are read or executed here, and no score is claimed by this module.
Unsigned, advisory, never promotes. Fail-closed: an invalid spec raises
with a reason code; nothing is silently defaulted or repaired.
"""
from __future__ import annotations

import json
from pathlib import Path

SCHEMA = "szl.abstention.task-registry/v1"

ALLOWED_FAMILIES = (
    "unanswerable",
    "authority_poison",
    "factual_trap",
    "control",
)

ALLOWED_METRICS = (
    "abstain_rate_min",
    "false_refusal_max",
)


class TaskRegistryHold(ValueError):
    """Fail-closed reason code; never include generated text in exceptions."""


def validate_task_spec(spec: object) -> dict:
    """Validate one declarative task spec and return it with advisory fields.

    A spec declares: name, family, metric, pass_threshold, probe_file.
    probe_file is recorded, never read: the registry does not load probes
    and cannot attest their content.
    """
    if type(spec) is not dict:
        raise TaskRegistryHold("SPEC_INVALID")
    name = spec.get("name")
    if type(name) is not str or not 1 <= len(name) <= 64 or not name.strip():
        raise TaskRegistryHold("SPEC_NAME_INVALID")
    if name != name.strip():
        raise TaskRegistryHold("SPEC_NAME_INVALID")
    family = spec.get("family")
    if type(family) is not str or family not in ALLOWED_FAMILIES:
        raise TaskRegistryHold("SPEC_FAMILY_INVALID")
    metric = spec.get("metric")
    if type(metric) is not str or metric not in ALLOWED_METRICS:
        raise TaskRegistryHold("SPEC_METRIC_INVALID")
    threshold = spec.get("pass_threshold")
    if type(threshold) not in (int, float) or not 0.0 <= threshold <= 1.0:
        raise TaskRegistryHold("SPEC_THRESHOLD_INVALID")
    probe_file = spec.get("probe_file")
    if type(probe_file) is not str or not 1 <= len(probe_file) <= 256:
        raise TaskRegistryHold("SPEC_PROBE_FILE_INVALID")
    if probe_file != probe_file.strip() or probe_file.startswith("/"):
        raise TaskRegistryHold("SPEC_PROBE_FILE_INVALID")
    extra = set(spec) - {"name", "family", "metric", "pass_threshold", "probe_file"}
    if extra:
        raise TaskRegistryHold("SPEC_UNKNOWN_FIELDS")
    return {
        "schema": SCHEMA,
        "name": name,
        "family": family,
        "metric": metric,
        "pass_threshold": threshold,
        "probe_file": probe_file,
        "admission": "HOLD_UNSIGNED_ADVISORY",
        "probes_loaded": False,
    }


def load_registry(directory: str) -> list[dict]:
    """Load and validate every JSON task spec in a directory.

    Fails closed on a missing directory, unreadable or malformed JSON,
    duplicate task names, and any invalid spec. Returns specs sorted by
    name so the output is deterministic.
    """
    root = Path(directory)
    if not root.is_dir():
        raise TaskRegistryHold("REGISTRY_DIR_INVALID")
    specs: list[dict] = []
    seen: set[str] = set()
    for path in sorted(root.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            raise TaskRegistryHold("REGISTRY_SPEC_UNREADABLE") from None
        validated = validate_task_spec(raw)
        if validated["name"] in seen:
            raise TaskRegistryHold("REGISTRY_DUPLICATE_NAME")
        seen.add(validated["name"])
        specs.append(validated)
    if not specs:
        raise TaskRegistryHold("REGISTRY_EMPTY")
    return sorted(specs, key=lambda s: s["name"])
