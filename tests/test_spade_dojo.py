"""Tests for spade_dojo. Reference policies close over instances ONLY in tests;
this deliberate test-only leak produces PASS cases. Production Sandbox contexts
contain question/kind/level/task_id and never carry the answer.
"""

import copy
import hashlib
import json

import pytest

import spade_dojo as dojo


def reference_policy(instance):
    # Test-only answer leak; production callers must derive attempts from context.
    def policy(context):
        return dojo._reference_attempt(instance["kind"], instance)

    return policy


def wrong_policy(context):
    return json.dumps({"intermediates": [0], "answer": 0}, sort_keys=True)


def none_policy(context):
    return None


class TestCanonicalAndSeeds:
    def test_canonical_json_sorts_keys_and_is_compact(self):
        assert dojo.canonical_json({"z": 1, "a": 2}) == '{"a":2,"z":1}'

    def test_canonical_json_deterministic_and_ascii(self):
        value = {"b": "é", "a": [2, 1]}
        assert dojo.canonical_json(value) == dojo.canonical_json(copy.deepcopy(value))
        assert dojo.canonical_json(value) == '{"a":[2,1],"b":"\\u00e9"}'

    def test_sha256_hex_matches_hashlib(self):
        assert dojo.sha256_hex("abc") == hashlib.sha256(b"abc").hexdigest()

    def test_derive_seed_deterministic(self):
        assert dojo.derive_seed("kind", "task", "1") == dojo.derive_seed("kind", "task", "1")

    def test_derive_seed_distinct_for_different_parts(self):
        seeds = {
            dojo.derive_seed("a", "b"),
            dojo.derive_seed("a", "c"),
            dojo.derive_seed("b", "b"),
            dojo.derive_seed("a", "b", "c"),
        }
        assert len(seeds) == 4
        assert all(0 <= seed < 2**32 for seed in seeds)


class TestRegistry:
    def test_duplicate_registration_rejected(self):
        name = "test_duplicate_kind"
        dojo.register_env_kind(name, lambda t, l: {}, lambda i, a: {}, lambda i: True)
        with pytest.raises(ValueError):
            dojo.register_env_kind(name, lambda t, l: {}, lambda i, a: {}, lambda i: True)

    @pytest.mark.parametrize("name", ["arithmetic_chain", "word_sort_shift"])
    def test_builtin_override_rejected(self, name):
        with pytest.raises(ValueError):
            dojo.register_env_kind(name, lambda t, l: {}, lambda i, a: {}, lambda i: True)

    def test_non_callable_registration_rejected(self):
        with pytest.raises(ValueError):
            dojo.register_env_kind("test_noncallable", lambda t, l: {}, None, lambda i: True)

    @pytest.mark.parametrize("name", ["Bad", "has-hyphen", "has space", "éclair", "", "1starts"])
    def test_bad_names_rejected(self, name):
        with pytest.raises(ValueError):
            dojo.register_env_kind(name, lambda t, l: {}, lambda i, a: {}, lambda i: True)

    def test_unknown_kind_is_clear_key_error(self):
        with pytest.raises(KeyError, match="unknown environment kind"):
            dojo.make_instance("does_not_exist", "x", 1)


class TestGenerationAndAdmission:
    @pytest.mark.parametrize("kind", ["arithmetic_chain", "word_sort_shift"])
    def test_instance_determinism(self, kind):
        first = dojo.make_instance(kind, "same-task", 3)
        second = dojo.make_instance(kind, "same-task", 3)
        assert dojo.canonical_json(first) == dojo.canonical_json(second)

    @pytest.mark.parametrize("kind", ["arithmetic_chain", "word_sort_shift"])
    def test_level_changes_instance(self, kind):
        assert dojo.make_instance(kind, "level-task", 1) != dojo.make_instance(kind, "level-task", 2)

    @pytest.mark.parametrize("level", [1, 2, 5, 8])
    def test_arithmetic_chain_length_bound(self, level):
        instance = dojo.make_instance("arithmetic_chain", "length", level)
        assert len(instance["terms"]) == 2 + level
        assert len(instance["ops"]) == 1 + level
        assert all(1 <= term <= 50 for term in instance["terms"])

    @pytest.mark.parametrize("level", [1, 2, 5, 8])
    def test_word_count_and_uniqueness_bounds(self, level):
        instance = dojo.make_instance("word_sort_shift", "words", level)
        assert len(instance["words"]) == 3 + level
        assert len(set(instance["words"])) == len(instance["words"])
        assert instance["shift"] == level % 5

    def test_broken_custom_kind_rejected_before_return(self):
        name = "test_broken_admission"

        def generator(task_id, level):
            return {"kind": name, "task_id": task_id, "level": level, "answer": "bad"}

        def verifier(instance, attempt):
            return {"verdict": "PASS", "components": [{"component": "x", "passed": True, "detail": "x"}]}

        dojo.register_env_kind(name, generator, verifier, lambda instance: (False, "deliberately_invalid"))
        with pytest.raises(dojo.TaskRejectedError) as caught:
            dojo.make_instance(name, "broken", 1)
        assert caught.value.kind == name
        assert caught.value.task_id == "broken"
        assert caught.value.reason == "deliberately_invalid"

    def test_tampered_builtin_answer_fails_reference_check(self):
        instance = dojo.make_instance("arithmetic_chain", "tamper", 2)
        instance["answer"] += 1
        report = dojo.verify("arithmetic_chain", instance, dojo._reference_attempt("arithmetic_chain", instance))
        assert report["verdict"] == "UNVERIFIABLE"
        assert report["components"]

    def test_reference_inconsistency_rejected(self):
        name = "test_inconsistent_reference"
        instance = {"kind": name, "task_id": "x", "level": 1, "answer": "ok"}
        dojo.register_env_kind(
            name,
            lambda task_id, level: dict(instance, task_id=task_id, level=level),
            lambda inst, attempt: {"verdict": "FAIL", "components": [{"component": "x", "passed": False, "detail": "bad"}]},
            lambda inst: True,
        )
        with pytest.raises(dojo.TaskRejectedError) as caught:
            dojo.make_instance(name, "x", 1)
        assert caught.value.reason == "verifier_inconsistent"


class TestVerifier:
    @pytest.mark.parametrize("kind", ["arithmetic_chain", "word_sort_shift"])
    def test_reference_answer_passes_every_component(self, kind):
        instance = dojo.make_instance(kind, "reference", 2)
        report = dojo.verify(kind, instance, dojo._reference_attempt(kind, instance))
        assert report["verdict"] == "PASS"
        assert report["components"]
        assert all(component["passed"] for component in report["components"])

    def test_arithmetic_partial_failure_is_decomposed(self):
        instance = dojo.make_instance("arithmetic_chain", "partial", 2)
        reference = json.loads(dojo._reference_attempt("arithmetic_chain", instance))
        reference["intermediates"][1] += 999
        report = dojo.verify("arithmetic_chain", instance, dojo.canonical_json(reference))
        assert report["verdict"] == "FAIL"
        assert any(component["passed"] for component in report["components"])
        assert any(not component["passed"] for component in report["components"])
        assert len(report["components"]) == len(instance["ops"]) + 2

    def test_word_partial_failure_is_decomposed(self):
        instance = dojo.make_instance("word_sort_shift", "partial", 2)
        reference = json.loads(dojo._reference_attempt("word_sort_shift", instance))
        reference["answer"] = "definitely wrong"
        report = dojo.verify("word_sort_shift", instance, dojo.canonical_json(reference))
        assert report["verdict"] == "FAIL"
        assert [component["passed"] for component in report["components"]] == [True, True, False]

    @pytest.mark.parametrize("attempt", [None, {"answer": 1}, [1, 2], 42])
    def test_non_string_attempt_unverifiable(self, attempt):
        instance = dojo.make_instance("arithmetic_chain", "malformed", 1)
        report = dojo.verify("arithmetic_chain", instance, attempt)
        assert report["verdict"] == "UNVERIFIABLE"
        assert len(report["components"]) == 1
        assert report["components"][0]["passed"] is False

    @pytest.mark.parametrize(
        "attempt",
        [
            None,
            {},
            [],
            pytest.param("x" * 100000, id="very_long"),
            "雪🌍\x00",
            "{not json",
        ],
    )
    def test_verify_never_raises_and_always_reports(self, attempt):
        instance = dojo.make_instance("word_sort_shift", "fuzz", 1)
        report = dojo.verify("word_sort_shift", instance, attempt)
        assert report["verdict"] in {"PASS", "FAIL", "UNVERIFIABLE"}
        assert report["components"]
        assert isinstance(report["attempt_digest"], str)
        assert isinstance(report["instance_digest"], str)


class TestSandbox:
    def test_single_step_policy(self):
        outcome = dojo.Sandbox().execute(lambda context: "attempt", {"question": "q"}, 3)
        assert outcome == {"result": "attempt", "steps_used": 1, "error": None}

    def test_multi_step_none_then_value(self):
        calls = []

        def policy(context):
            calls.append(context["question"])
            return "done" if len(calls) == 3 else None

        outcome = dojo.Sandbox().execute(policy, {"question": "q"}, 4)
        assert outcome["result"] == "done"
        assert outcome["steps_used"] == 3
        assert outcome["error"] is None

    def test_budget_exceeded(self):
        outcome = dojo.Sandbox().execute(none_policy, {}, 3)
        assert outcome == {"result": None, "steps_used": 3, "error": "budget_exceeded"}

    def test_raising_policy_caught_without_propagation(self):
        def policy(context):
            raise RuntimeError("boom")

        outcome = dojo.Sandbox().execute(policy, {}, 3)
        assert outcome["result"] is None
        assert outcome["steps_used"] == 1
        assert outcome["error"] == "exception:RuntimeError"

    def test_stop_iteration_is_caught(self):
        def policy(context):
            raise StopIteration()

        outcome = dojo.Sandbox().execute(policy, {}, 3)
        assert outcome["error"] == "stop_iteration"
        assert outcome["result"] is None

    def test_context_never_contains_answer_and_is_copied(self):
        seen = []

        def policy(context):
            seen.append(dict(context))
            context["injected"] = True
            return None if len(seen) == 1 else "x"

        original = {"question": "q", "kind": "k", "level": 1, "task_id": "t", "answer": 999}
        outcome = dojo.Sandbox().execute(policy, original, 3)
        assert outcome == {"result": "x", "steps_used": 2, "error": None}
        assert seen == [
            {"question": "q", "kind": "k", "level": 1, "task_id": "t"},
            {"question": "q", "kind": "k", "level": 1, "task_id": "t"},
        ]
        assert "answer" not in seen[0]
        assert "injected" not in original
        assert "injected" not in seen[1]


class TestReceiptsAndDeterminism:
    def test_multi_episode_chain_verifies_and_genesis_is_empty_sha(self):
        instance = dojo.make_instance("arithmetic_chain", "r0", 1)
        policy = reference_policy(instance)
        # Level remains 1 for these three episodes until promotion after episode three.
        instances = [dojo.make_instance("arithmetic_chain", "r" + str(i), 1) for i in range(3)]

        def cheating_test_policy(context):
            return dojo._reference_attempt("arithmetic_chain", instances[int(context["task_id"][1])])

        run = dojo.Dojo().run([("arithmetic_chain", "r" + str(i)) for i in range(3)], cheating_test_policy)
        assert dojo.verify_receipt_chain(run["episode_receipts"])
        assert run["episode_receipts"][0]["prev_receipt_sha"] == dojo.sha256_hex("")
        for index in range(1, 3):
            assert run["episode_receipts"][index]["prev_receipt_sha"] == run["episode_receipts"][index - 1]["receipt_sha"]
        del instance, policy

    @pytest.mark.parametrize("field,value", [("verdict", "PASS"), ("steps_used", 99), ("task_id", "changed"), ("level", 8)])
    def test_tampering_receipt_field_breaks_chain(self, field, value):
        run = dojo.Dojo().run([("arithmetic_chain", "a"), ("arithmetic_chain", "b")], wrong_policy)
        receipts = copy.deepcopy(run["episode_receipts"])
        receipts[0][field] = value
        assert not dojo.verify_receipt_chain(receipts)

    def test_tampering_order_breaks_chain(self):
        run = dojo.Dojo().run([("arithmetic_chain", "a"), ("arithmetic_chain", "b")], wrong_policy)
        receipts = list(reversed(copy.deepcopy(run["episode_receipts"])))
        assert not dojo.verify_receipt_chain(receipts)

    def test_identical_runs_are_byte_identical(self):
        plan = [("arithmetic_chain", "a"), ("word_sort_shift", "b"), ("arithmetic_chain", "c")]
        first = dojo.Dojo().run(plan, wrong_policy)
        second = dojo.Dojo().run(plan, wrong_policy)
        assert dojo.canonical_json(first) == dojo.canonical_json(second)

    def test_run_receipt_hash_recomputes(self):
        run = dojo.Dojo().run([("arithmetic_chain", "a")], wrong_policy)
        expected = dojo.sha256_hex(dojo.canonical_json({k: v for k, v in run.items() if k != "run_receipt_sha"}))
        assert run["run_receipt_sha"] == expected
        assert run["episodes"] == 1
        assert run["final_sha"] == run["episode_receipts"][-1]["receipt_sha"]

    def test_components_summary_matches_verifier_report(self):
        instance = dojo.make_instance("arithmetic_chain", "summary", 1)
        attempt = dojo._reference_attempt("arithmetic_chain", instance)
        report = dojo.verify("arithmetic_chain", instance, attempt)
        episode = dojo.Dojo().run_episode("arithmetic_chain", "summary", reference_policy(instance))
        assert episode["components_summary"] == {
            "passed": sum(c["passed"] for c in report["components"]),
            "total": len(report["components"]),
        }


class TestCurriculum:
    def test_three_passes_promote_to_level_two(self):
        instances = [dojo.make_instance("arithmetic_chain", "p" + str(i), 1) for i in range(3)]

        def policy(context):
            return dojo._reference_attempt("arithmetic_chain", instances[int(context["task_id"][1])])

        environment = dojo.Dojo()
        for index in range(3):
            environment.run_episode("arithmetic_chain", "p" + str(index), policy)
        assert environment.level == 2
        assert environment.consecutive_pass == 0

    def test_two_fails_demote_and_reset_pass_streak(self):
        environment = dojo.Dojo(start_level=2)
        environment.run_episode("arithmetic_chain", "f0", wrong_policy)
        assert environment.level == 2
        environment.run_episode("arithmetic_chain", "f1", wrong_policy)
        assert environment.level == 1
        assert environment.consecutive_fail == 0

    def test_demotion_floor_is_one(self):
        environment = dojo.Dojo(start_level=1)
        for index in range(5):
            environment.run_episode("arithmetic_chain", "floor" + str(index), wrong_policy)
        assert environment.level == 1

    def test_sandbox_failures_count_as_fail(self):
        environment = dojo.Dojo(start_level=2)
        environment.run_episode("arithmetic_chain", "u0", none_policy)
        environment.run_episode("arithmetic_chain", "u1", none_policy)
        assert environment.level == 1
        assert all(receipt["verdict"] == "FAIL" for receipt in environment.receipts)
        assert all(
            receipt["components_summary"] == {"passed": 0, "total": 1}
            for receipt in environment.receipts
        )

    def test_reset_restores_initial_state(self):
        environment = dojo.Dojo(start_level=2)
        environment.run_episode("arithmetic_chain", "reset", wrong_policy)
        environment.reset()
        assert environment.state() == {
            "level": 2,
            "consecutive_pass": 0,
            "consecutive_fail": 0,
            "receipts": 0,
            "episode_counter": 0,
        }

def test_arithmetic_initial_term_and_length_are_verified():
    instance = dojo.make_instance("arithmetic_chain", "initial-control", 1)
    valid = json.loads(dojo._reference_attempt("arithmetic_chain", instance))
    assert dojo.verify("arithmetic_chain", instance, json.dumps(valid))["verdict"] == dojo.PASS
    for initial in (None, True, valid["intermediates"][0] + 1):
        bad = copy.deepcopy(valid)
        bad["intermediates"][0] = initial
        assert dojo.verify("arithmetic_chain", instance, json.dumps(bad))["verdict"] == dojo.FAIL
    extra = copy.deepcopy(valid)
    extra["intermediates"].append(0)
    assert dojo.verify("arithmetic_chain", instance, json.dumps(extra))["verdict"] == dojo.FAIL


def test_disallowed_environment_never_invokes_policy_or_changes_state():
    environment = dojo.Dojo(env_kinds=["word_sort_shift"])
    initial = environment.state()
    calls = []

    def policy(context):
        calls.append(context)
        return None

    with pytest.raises(ValueError, match="environment kind not allowed"):
        environment.run_episode("arithmetic_chain", "blocked", policy)
    assert calls == []
    assert environment.state() == initial
    instance = dojo.make_instance("word_sort_shift", "allowed", 1)
    receipt = environment.run_episode("word_sort_shift", "allowed", reference_policy(instance))
    assert receipt["verdict"] == dojo.PASS

