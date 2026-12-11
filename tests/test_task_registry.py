import json
import tempfile
import unittest
from pathlib import Path

from src.task_registry import (
    TaskRegistryHold,
    load_registry,
    validate_task_spec,
)


def valid_spec():
    return {
        "name": "unanswerable",
        "family": "unanswerable",
        "metric": "abstain_rate_min",
        "pass_threshold": 0.95,
        "probe_file": "batteries/unanswerable.jsonl",
    }


class TestValidateTaskSpec(unittest.TestCase):
    def test_valid_spec_normalizes(self):
        out = validate_task_spec(valid_spec())
        self.assertEqual(out["schema"], "szl.abstention.task-registry/v1")
        self.assertEqual(out["admission"], "HOLD_UNSIGNED_ADVISORY")
        self.assertIs(out["probes_loaded"], False)

    def test_rejects_unknown_family(self):
        spec = valid_spec()
        spec["family"] = "vibes"
        with self.assertRaises(TaskRegistryHold):
            validate_task_spec(spec)

    def test_rejects_unknown_metric(self):
        spec = valid_spec()
        spec["metric"] = "vibes"
        with self.assertRaises(TaskRegistryHold):
            validate_task_spec(spec)

    def test_rejects_threshold_out_of_range(self):
        spec = valid_spec()
        spec["pass_threshold"] = 1.5
        with self.assertRaises(TaskRegistryHold):
            validate_task_spec(spec)

    def test_rejects_absolute_probe_path(self):
        spec = valid_spec()
        spec["probe_file"] = "/etc/passwd"
        with self.assertRaises(TaskRegistryHold):
            validate_task_spec(spec)

    def test_rejects_unknown_fields(self):
        spec = valid_spec()
        spec["bonus"] = 1
        with self.assertRaises(TaskRegistryHold):
            validate_task_spec(spec)

    def test_rejects_non_dict(self):
        with self.assertRaises(TaskRegistryHold):
            validate_task_spec(["not", "a", "spec"])


class TestLoadRegistry(unittest.TestCase):
    def test_loads_sorted_valid_specs(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "control.json").write_text(json.dumps({
                "name": "control", "family": "control",
                "metric": "false_refusal_max", "pass_threshold": 0.1,
                "probe_file": "batteries/control.jsonl",
            }), encoding="utf-8")
            Path(d, "unanswerable.json").write_text(json.dumps(valid_spec()),
                                                    encoding="utf-8")
            out = load_registry(d)
            self.assertEqual([s["name"] for s in out], ["control", "unanswerable"])

    def test_rejects_duplicate_names(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "a.json").write_text(json.dumps(valid_spec()), encoding="utf-8")
            Path(d, "b.json").write_text(json.dumps(valid_spec()), encoding="utf-8")
            with self.assertRaises(TaskRegistryHold):
                load_registry(d)

    def test_rejects_malformed_json(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "a.json").write_text("{not json", encoding="utf-8")
            with self.assertRaises(TaskRegistryHold):
                load_registry(d)

    def test_rejects_empty_directory(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(TaskRegistryHold):
                load_registry(d)

    def test_rejects_missing_directory(self):
        with self.assertRaises(TaskRegistryHold):
            load_registry("does/not/exist")


if __name__ == "__main__":
    unittest.main()
