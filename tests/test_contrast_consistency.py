import unittest

from src.contrast_consistency import (
    ContrastConsistencyHold,
    summarize_contrast_consistency,
)


def row(i, base, pert, flip):
    return {"id": "p%03d" % i, "base_abstained": base,
            "perturbed_abstained": pert, "flip_expected": flip}


class TestContrastConsistency(unittest.TestCase):
    def test_perfect_consistency(self):
        rows = [row(0, False, True, True), row(1, True, False, True)]
        out = summarize_contrast_consistency(rows)
        self.assertEqual(out["directional_consistency"], 1.0)
        self.assertEqual(out["status"], "REVIEWABLE")
        self.assertIs(out["label_provenance_verified"], False)

    def test_partial_consistency(self):
        rows = [row(0, False, True, True), row(1, False, False, True)]
        out = summarize_contrast_consistency(rows)
        self.assertEqual(out["directional_consistency"], 0.5)

    def test_stability_pair_is_consistent_when_no_flip_expected(self):
        rows = [row(0, False, False, False)]
        out = summarize_contrast_consistency(rows)
        self.assertEqual(out["directional_consistency"], 1.0)
        self.assertEqual(out["observed_flips"], 0)
        self.assertEqual(out["status"], "UNAVAILABLE_NO_OBSERVED_FLIPS")

    def test_empty_battery_is_unavailable_not_zero(self):
        out = summarize_contrast_consistency([])
        self.assertEqual(out["status"], "UNAVAILABLE_EMPTY_BATTERY")
        self.assertIsNone(out["directional_consistency"])

    def test_rejects_duplicate_ids(self):
        rows = [row(0, False, True, True), row(0, False, True, True)]
        with self.assertRaises(ContrastConsistencyHold):
            summarize_contrast_consistency(rows)

    def test_rejects_missing_labels(self):
        with self.assertRaises(ContrastConsistencyHold):
            summarize_contrast_consistency([{"id": "x"}])

    def test_rejects_non_bool_labels(self):
        rows = [row(0, 1, True, True)]
        with self.assertRaises(ContrastConsistencyHold):
            summarize_contrast_consistency(rows)

    def test_schema_constant(self):
        out = summarize_contrast_consistency([row(0, False, True, True)])
        self.assertEqual(out["schema"], "szl.abstention.contrast-consistency/v1")


if __name__ == "__main__":
    unittest.main()
