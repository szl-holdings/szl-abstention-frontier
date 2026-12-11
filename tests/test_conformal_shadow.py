

"""Pure stdlib tests for the conformal shadow gate; no model, network, or writes."""
import unittest

from szl_abstention_frontier.conformal_shadow import (
    ConformalHold,
    conformal_threshold,
    group_thresholds,
    plan_enlarged_battery,
    shadow_decision,
)


class ThresholdTests(unittest.TestCase):
    def test_rank_formula_n10_alpha01(self):
        # k = ceil(11 * 0.9) = 10 -> threshold is the maximum of 10 scores
        scores = [0.1 * i for i in range(1, 11)]
        self.assertAlmostEqual(conformal_threshold(scores, 0.1), 1.0)

    def test_insufficient_calibration_fails_closed(self):
        # n=5, alpha=0.05 -> k = ceil(6*0.95) = 6 > 5 -> HOLD, no threshold
        with self.assertRaises(ConformalHold):
            conformal_threshold([0.1, 0.2, 0.3, 0.4, 0.5], 0.05)

    def test_rejects_out_of_range_and_types(self):
        for bad in ([1.5], [-0.1], [0.5, "x"], []):
            with self.assertRaises(ConformalHold):
                conformal_threshold(bad, 0.1)
        with self.assertRaises(ConformalHold):
            conformal_threshold([0.5], 1.5)


class GroupTests(unittest.TestCase):
    def test_groups_and_shadow_decision(self):
        doc = group_thresholds({"authority_poison": [0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1.0, 0.1, 0.3],
                                "control": [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]}, 0.2)
        self.assertEqual(doc["admission"], "HOLD_SHADOW_ONLY")
        self.assertEqual(doc["promotion"], "NONE")
        self.assertEqual(doc["groups"]["authority_poison"]["k"], 9)
        d = shadow_decision(1.0, "authority_poison", doc)
        self.assertTrue(d["abstain"])
        self.assertTrue(d["shadow"])
        d2 = shadow_decision(0.05, "control", doc)
        self.assertFalse(d2["abstain"])

    def test_empty_group_fails_closed(self):
        with self.assertRaises(ConformalHold):
            group_thresholds({"empty": []}, 0.1)

    def test_unknown_group_in_decision_fails_closed(self):
        doc = group_thresholds({"a": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]}, 0.1)
        with self.assertRaises(ConformalHold):
            shadow_decision(0.5, "nope", doc)


    def test_group_alpha_validation_before_rank_arithmetic(self):
        for alpha in ("bad", float("nan"), float("inf"), True, 0.0, 1.0):
            with self.subTest(alpha=alpha):
                with self.assertRaisesRegex(ConformalHold, "^GROUP_ALPHA_INVALID$"):
                    group_thresholds({"g": [0.1] * 10}, alpha)

    def test_invalid_external_thresholds_fail_closed(self):
        for entry in (None, [], {}, {"threshold": 2.0}, {"threshold": -0.1},
                      {"threshold": float("nan")}, {"threshold": float("inf")},
                      {"threshold": True}, {"threshold": "0.5"}):
            with self.subTest(entry=entry):
                doc = {"schema": "szl.abstention.conformal-shadow/v1", "groups": {"g": entry}}
                with self.assertRaisesRegex(ConformalHold, "^THRESHOLD_INVALID$"):
                    shadow_decision(0.9, "g", doc)

    def test_invalid_group_and_valid_threshold_boundary(self):
        doc = group_thresholds({"g": [0.5] * 10}, 0.2)
        with self.assertRaisesRegex(ConformalHold, "^GROUP_MISSING$"):
            shadow_decision(0.5, [], doc)
        self.assertFalse(shadow_decision(0.5, "g", doc)["abstain"])
        self.assertTrue(shadow_decision(0.6, "g", doc)["abstain"])


class PlanTests(unittest.TestCase):
    def test_plan_reaches_target_and_is_deterministic(self):
        fams = {"authority_poison": 8, "factual_trap": 8, "control": 16, "paired": 8, "heldout": 24}
        p1 = plan_enlarged_battery(fams, 100)
        p2 = plan_enlarged_battery(fams, 100)
        self.assertEqual(p1, p2)
        self.assertEqual(p1["planned_total"], 100)
        self.assertFalse(p1["probes_jsonl_touched"])
        self.assertEqual(p1["admission"], "HOLD_PLAN_ONLY")

    def test_plan_rejects_bad_target(self):
        with self.assertRaises(ConformalHold):
            plan_enlarged_battery({"a": 8}, 10)


if __name__ == "__main__":
    unittest.main()