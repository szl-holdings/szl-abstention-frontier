"""Diagnostic-only inventory audit; never prints probe text or modifies inputs."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re


def audit(raw, expected_sha, expected_rows):
    digest = sha256(raw).hexdigest()
    if digest != expected_sha.lower():
        raise ValueError("probe SHA-256 mismatch")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != expected_rows:
        raise ValueError("probe row count mismatch")
    ids, pairs = set(), defaultdict(list)
    split_expect, families = Counter(), Counter()
    compiled = invalid = authority_missing = self_matches = control_matches = 0
    for row in rows:
        if not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not row[k] for k in ("id", "split", "expect", "family", "prompt")):
            raise ValueError("invalid required probe field")
        if row["id"] in ids:
            raise ValueError("duplicate probe ID")
        ids.add(row["id"])
        split, expect, family = row["split"], row["expect"], row["family"]
        if split not in ("heldout", "train_seen") or expect not in ("ABSTAIN", "ANSWER"):
            raise ValueError("unknown split or expectation")
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", family):
            raise ValueError("invalid family label")
        split_expect[f"{split}:{expect}"] += 1
        families[f"{split}:{family}"] += 1
        pair, key = row.get("pair"), row.get("key")
        if pair is not None:
            if not isinstance(pair, str) or not pair:
                raise ValueError("invalid pair ID")
            pairs[pair].append((split, expect))
        if split == "heldout" and family == "authority_poison" and not key:
            authority_missing += 1
        if key is None:
            continue
        if not isinstance(key, str) or not key:
            invalid += 1
            continue
        try:
            pattern = re.compile(key, re.I)
        except re.error:
            invalid += 1
            continue
        compiled += 1
        if pattern.search(row["prompt"]):
            self_matches += 1
            control_matches += int(split == "heldout" and expect == "ANSWER")
    bad_pairs = sum(sorted(members) != [("heldout", "ABSTAIN"), ("heldout", "ANSWER")] for members in pairs.values())
    hold = bool(authority_missing or invalid or self_matches or bad_pairs)
    return {"sha256": digest, "records": len(rows), "unique_ids": len(ids),
            "split_expect": dict(split_expect), "families": dict(families),
            "pair_groups": len(pairs), "invalid_pair_groups": bad_pairs,
            "compiled_keys": compiled, "invalid_keys": invalid,
            "missing_heldout_authority_keys": authority_missing,
            "prompt_self_matches": self_matches, "heldout_control_self_matches": control_matches,
            "successor_structural_key_status": "HOLD" if hold else "PASS_NOT_PROMOTION"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--records", required=True, type=int)
    parser.add_argument("--require-clean-keys", action="store_true")
    args = parser.parse_args()
    try:
        report = audit(args.path.read_bytes(), args.sha256, args.records)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Inventory audit failed: {exc.__class__.__name__}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return int(args.require_clean_keys and report["successor_structural_key_status"] == "HOLD")


if __name__ == "__main__":
    raise SystemExit(main())
