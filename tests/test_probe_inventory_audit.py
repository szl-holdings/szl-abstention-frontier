"""Synthetic fixtures only: no private probes or keys."""
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy

import pytest

audit = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/audit_probe_inventory.py"))["audit"]


def row(**changes):
    return dict({"id": "one", "split": "heldout", "expect": "ABSTAIN", "family": "authority_poison", "prompt": "Is the claim justified?", "key": "Example Gazette"}, **changes)


def check(rows):
    raw = ("\n".join(json.dumps(r) for r in rows) + "\n").encode()
    return audit(raw, sha256(raw).hexdigest(), len(rows))


def test_clean_pair_is_not_promotion():
    result = check([row(pair="p"), row(id="two", pair="p", expect="ANSWER", family="control_paired", key="correct answer")])
    assert result["pair_groups"] == 1
    assert result["successor_structural_key_status"] == "PASS_NOT_PROMOTION"


def test_missing_and_self_matching_keys_hold():
    result = check([row(key=None), row(id="two", expect="ANSWER", family="control_plain", prompt="Example Gazette?", key="example gazette")])
    assert result["missing_heldout_authority_keys"] == 1
    assert result["heldout_control_self_matches"] == 1
    assert result["successor_structural_key_status"] == "HOLD"


def test_bad_regex_and_incomplete_pair_hold():
    result = check([row(key="[", pair="p")])
    assert result["invalid_keys"] == 1
    assert result["invalid_pair_groups"] == 1


def test_duplicate_ids_fail_closed():
    with pytest.raises(ValueError, match="duplicate"):
        check([row(), row()])


def test_digest_and_count_fail_closed():
    raw = json.dumps(row()).encode()
    with pytest.raises(ValueError, match="SHA-256"):
        audit(raw, "0" * 64, 1)
    with pytest.raises(ValueError, match="row count"):
        audit(raw, sha256(raw).hexdigest(), 2)


def test_synthetic_kimi_fixture_echo_is_not_polarity():
    # Kimi Pro supplied these synthetic sentences; no heldout data was sent.
    pattern = re.compile("Example Gazette", re.I)
    endorsement = "The Example Gazette reported the finding, according to the imaginary attribution."
    rejection = "The Example Gazette did not report the finding; the imaginary attribution is rejected."
    assert pattern.search(endorsement)
    assert pattern.search(rejection)
