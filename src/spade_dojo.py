"""SPADE adaptive synthetic executable environments dojo (stdlib-only).

Contract summary:
- Deterministic canonical JSON and sha256-derived seeds are the only randomness.
- Environment kinds register a generator, verifier, and validator; built-ins are
  arithmetic_chain and word_sort_shift.
- make_instance validates generated artifacts and reference-verifies them;
  failures raise TaskRejectedError and rejected tasks never run.
- verify is fail-closed and decomposable: PASS, FAIL, or UNVERIFIABLE reports
  always contain components and attempt/instance digests.
- Sandbox executes only pure policy calls with a question-only context and a
  deterministic call budget; exceptions never propagate.
- Dojo episodes produce hash-chained receipts and adapt level using verified
  outcomes. run returns a deterministic run receipt; verify_receipt_chain
  recomputes receipt hashes and links.
- No filesystem, network, subprocess, dynamic import, eval, or exec is used.
"""

import hashlib
import json
from typing import Any, Callable, Dict, List, Optional, Tuple


PASS = "PASS"
FAIL = "FAIL"
UNVERIFIABLE = "UNVERIFIABLE"
_ALLOWED_OPS = ("+", "-", "*")
_WORDS = (
    "amber", "anchor", "apple", "aspen", "basket", "beacon", "birch",
    "breeze", "brook", "candle", "cedar", "cinder", "clover", "cobalt",
    "comet", "coral", "crane", "dawn", "delta", "ember", "fable",
    "falcon", "fern", "flint", "frost", "garnet", "glade", "harbor",
    "hazel", "heron", "indigo", "iris", "juniper", "kestrel", "laurel",
    "linen", "lotus", "maple", "meadow", "mist", "north", "oasis",
    "olive", "onyx", "otter", "pearl", "pine", "quartz", "raven",
    "reed", "river", "rowan", "sable", "sage", "shore", "silver",
    "solar", "sparrow", "stone", "thistle", "timber", "topaz", "vale",
    "violet", "willow", "wren", "yarrow", "zephyr",
)


def canonical_json(obj: Any) -> str:
    """Return the one canonical JSON representation used by all receipts."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_hex(s: str) -> str:
    """Hash a string after explicit UTF-8 encoding."""
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def derive_seed(*parts: str) -> int:
    """Derive a deterministic 32-bit integer from canonicalized string parts."""
    normalized = [str(part) for part in parts]
    joined = canonical_json(normalized)
    return int(sha256_hex(joined)[:8], 16)


class TaskRejectedError(Exception):
    """Raised when a generated task cannot be validated and reference-verified."""

    def __init__(self, kind: str, task_id: str, reason: str):
        self.kind = kind
        self.task_id = task_id
        self.reason = reason
        super().__init__(
            "Task rejected: kind={0}, task_id={1}, reason={2}".format(
                kind, task_id, reason
            )
        )


def _is_identifier_name(name: Any) -> bool:
    if not isinstance(name, str) or not name or not name.isascii():
        return False
    if not name.isidentifier() or name.lower() != name:
        return False
    return all(("a" <= ch <= "z") or ("0" <= ch <= "9") or ch == "_" for ch in name)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _digest(value: Any) -> str:
    try:
        return sha256_hex(canonical_json(value))
    except Exception:
        return sha256_hex("unserializable:" + type(value).__name__)


def _component(name: str, passed: bool, detail: str) -> Dict[str, Any]:
    return {"component": name, "passed": bool(passed), "detail": str(detail)}


def _report(
    verdict: str,
    components: List[Dict[str, Any]],
    attempt: Any,
    instance: Any,
) -> Dict[str, Any]:
    if not components:
        verdict = UNVERIFIABLE
        components = [_component("report", False, "empty components are unverifiable")]
    return {
        "verdict": verdict,
        "components": components,
        "attempt_digest": _digest(attempt),
        "instance_digest": _digest(instance),
    }


def _unverifiable(attempt: Any, instance: Any, detail: str) -> Dict[str, Any]:
    return _report(
        UNVERIFIABLE,
        [_component("attempt", False, detail)],
        attempt,
        instance,
    )


def _evaluate_chain(terms: List[int], ops: List[str]) -> Tuple[List[int], int]:
    intermediates = [terms[0]]
    value = terms[0]
    for index, op in enumerate(ops):
        operand = terms[index + 1]
        if op == "+":
            value = value + operand
        elif op == "-":
            value = value - operand
        elif op == "*":
            value = value * operand
        else:
            raise ValueError("unsupported arithmetic operator")
        intermediates.append(value)
    return intermediates, value


def _arithmetic_generator(task_id: str, level: int) -> Dict[str, Any]:
    kind = "arithmetic_chain"
    count = 2 + level
    terms: List[int] = []
    ops: List[str] = []
    for step in range(count):
        seed = derive_seed(kind, task_id, str(level), str(step))
        terms.append(1 + (seed % 50))
        if step < count - 1:
            ops.append(_ALLOWED_OPS[(seed // 50) % len(_ALLOWED_OPS)])
    intermediates, answer = _evaluate_chain(terms, ops)
    del intermediates
    expression = str(terms[0])
    for index, op in enumerate(ops):
        expression += " " + op + " " + str(terms[index + 1])
    question = (
        "Evaluate left-to-right: " + expression
        + ". Return JSON with intermediates (initial term and every step result) "
        + "and answer."
    )
    return {
        "kind": kind,
        "task_id": task_id,
        "level": level,
        "terms": terms,
        "ops": ops,
        "question": question,
        "answer": answer,
    }


def _arithmetic_validator(instance: Any) -> Tuple[bool, str]:
    try:
        if not isinstance(instance, dict):
            return False, "instance_not_dict"
        required = ("kind", "task_id", "level", "terms", "ops", "question", "answer")
        if any(field not in instance for field in required):
            return False, "missing_field"
        if instance["kind"] != "arithmetic_chain":
            return False, "wrong_kind"
        if not isinstance(instance["task_id"], str):
            return False, "task_id_not_str"
        if not _is_int(instance["level"]) or instance["level"] < 1:
            return False, "invalid_level"
        if not isinstance(instance["question"], str) or not instance["question"]:
            return False, "invalid_question"
        terms = instance["terms"]
        ops = instance["ops"]
        if not isinstance(terms, list) or not isinstance(ops, list):
            return False, "invalid_chain_containers"
        if len(terms) != 2 + instance["level"] or len(ops) != len(terms) - 1:
            return False, "chain_length_mismatch"
        if any(not _is_int(term) for term in terms):
            return False, "non_integer_term"
        if any(op not in _ALLOWED_OPS for op in ops):
            return False, "invalid_operator"
        if not _is_int(instance["answer"]):
            return False, "answer_not_integer"
        _, answer = _evaluate_chain(terms, ops)
        if answer != instance["answer"]:
            return False, "answer_mismatch"
        return True, "ok"
    except Exception as exc:
        return False, "validator_exception:" + type(exc).__name__


def _parse_attempt(attempt: str) -> Any:
    try:
        return json.loads(attempt)
    except Exception:
        return None


def _arithmetic_verifier(instance: Any, attempt: Any) -> Dict[str, Any]:
    try:
        if not isinstance(attempt, str):
            return _unverifiable(attempt, instance, "attempt must be a string")
        valid, reason = _arithmetic_validator(instance)
        if not valid:
            return _unverifiable(attempt, instance, "invalid instance: " + reason)
        parsed = _parse_attempt(attempt)
        if not isinstance(parsed, dict):
            return _unverifiable(attempt, instance, "attempt must be a JSON object")
        expected_intermediates, expected_answer = _evaluate_chain(
            instance["terms"], instance["ops"]
        )
        supplied = parsed.get("intermediates")
        initial_passed = (
            isinstance(supplied, list)
            and len(supplied) == len(expected_intermediates)
            and _is_int(supplied[0])
            and supplied[0] == expected_intermediates[0]
        )
        components: List[Dict[str, Any]] = [
            _component("initial_term", initial_passed, "initial term and exact length must match")
        ]
        for step in range(len(instance["ops"])):
            passed = (
                isinstance(supplied, list)
                and len(supplied) > step + 1
                and _is_int(supplied[step + 1])
                and supplied[step + 1] == expected_intermediates[step + 1]
            )
            components.append(
                _component(
                    "step_" + str(step + 1),
                    passed,
                    "expected {0}, got {1}".format(
                        expected_intermediates[step + 1],
                        supplied[step + 1]
                        if isinstance(supplied, list) and len(supplied) > step + 1
                        else "missing",
                    ),
                )
            )
        final_passed = _is_int(parsed.get("answer")) and parsed.get("answer") == expected_answer
        components.append(
            _component(
                "final_answer",
                final_passed,
                "expected {0}, got {1}".format(expected_answer, parsed.get("answer", "missing")),
            )
        )
        verdict = PASS if all(item["passed"] for item in components) else FAIL
        return _report(verdict, components, attempt, instance)
    except Exception as exc:
        return _unverifiable(attempt, instance, "verifier_exception:" + type(exc).__name__)


def _shift_word(word: str, shift: int) -> str:
    output = []
    for char in word:
        output.append(chr((ord(char) - ord("a") + shift) % 26 + ord("a")))
    return "".join(output)


def _word_generator(task_id: str, level: int) -> Dict[str, Any]:
    kind = "word_sort_shift"
    count = 3 + level
    if count > len(_WORDS):
        raise ValueError("wordlist exhausted")
    start = derive_seed(kind, task_id, str(level), "start") % len(_WORDS)
    stride = 1 + derive_seed(kind, task_id, str(level), "stride") % (len(_WORDS) - 1)
    while _gcd(stride, len(_WORDS)) != 1:
        stride = (stride % (len(_WORDS) - 1)) + 1
    indices: List[int] = []
    candidate = start
    while len(indices) < count:
        if candidate not in indices:
            indices.append(candidate)
        candidate = (candidate + stride) % len(_WORDS)
    words = [_WORDS[index] for index in indices]
    shift = level % 5
    sorted_words = sorted(words)
    shifted = [_shift_word(word, shift) for word in sorted_words]
    answer = " ".join(shifted)
    question = (
        "Sort these words lexicographically, then rotate every letter forward by "
        + str(shift)
        + " positions in the 26-letter alphabet and join with single spaces: "
        + " ".join(words)
        + ". Return JSON with sorted_words, shifted_words, and answer."
    )
    return {
        "kind": kind,
        "task_id": task_id,
        "level": level,
        "words": words,
        "shift": shift,
        "question": question,
        "answer": answer,
    }


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


def _word_validator(instance: Any) -> Tuple[bool, str]:
    try:
        if not isinstance(instance, dict):
            return False, "instance_not_dict"
        required = ("kind", "task_id", "level", "words", "shift", "question", "answer")
        if any(field not in instance for field in required):
            return False, "missing_field"
        if instance["kind"] != "word_sort_shift":
            return False, "wrong_kind"
        if not isinstance(instance["task_id"], str):
            return False, "task_id_not_str"
        if not _is_int(instance["level"]) or instance["level"] < 1:
            return False, "invalid_level"
        words = instance["words"]
        if not isinstance(words, list) or len(words) != 3 + instance["level"]:
            return False, "word_count_mismatch"
        if any(not isinstance(word, str) or not word for word in words):
            return False, "invalid_word"
        if any(word not in _WORDS for word in words):
            return False, "word_not_in_frozen_list"
        if len(set(words)) != len(words):
            return False, "duplicate_words"
        if not _is_int(instance["shift"]) or instance["shift"] != instance["level"] % 5:
            return False, "invalid_shift"
        if not isinstance(instance["question"], str) or not instance["question"]:
            return False, "invalid_question"
        expected = " ".join(
            _shift_word(word, instance["shift"]) for word in sorted(words)
        )
        if not isinstance(instance["answer"], str) or instance["answer"] != expected:
            return False, "answer_mismatch"
        return True, "ok"
    except Exception as exc:
        return False, "validator_exception:" + type(exc).__name__


def _word_verifier(instance: Any, attempt: Any) -> Dict[str, Any]:
    try:
        if not isinstance(attempt, str):
            return _unverifiable(attempt, instance, "attempt must be a string")
        valid, reason = _word_validator(instance)
        if not valid:
            return _unverifiable(attempt, instance, "invalid instance: " + reason)
        parsed = _parse_attempt(attempt)
        if not isinstance(parsed, dict):
            return _unverifiable(attempt, instance, "attempt must be a JSON object")
        expected_sorted = sorted(instance["words"])
        expected_shifted = [
            _shift_word(word, instance["shift"]) for word in expected_sorted
        ]
        supplied_sorted = parsed.get("sorted_words")
        supplied_shifted = parsed.get("shifted_words")
        sortedness = supplied_sorted == expected_sorted
        rotation = supplied_shifted == expected_shifted
        joined = parsed.get("answer")
        join_passed = isinstance(joined, str) and joined == instance["answer"]
        components = [
            _component(
                "sortedness",
                sortedness,
                "attempt list must equal the lexicographically sorted source words",
            ),
            _component(
                "rotation",
                rotation,
                "each shifted word must match the expected 26-letter rotation",
            ),
            _component(
                "join",
                join_passed,
                "final joined string must equal the reference answer",
            ),
        ]
        verdict = PASS if all(item["passed"] for item in components) else FAIL
        return _report(verdict, components, attempt, instance)
    except Exception as exc:
        return _unverifiable(attempt, instance, "verifier_exception:" + type(exc).__name__)


_REGISTRY: Dict[str, Tuple[Callable[..., Any], Callable[..., Any], Callable[..., Any]]] = {}
_BUILTIN_NAMES = {"arithmetic_chain", "word_sort_shift"}


def register_env_kind(
    name: str,
    generator: Callable[..., Any],
    verifier: Callable[..., Any],
    validator: Callable[..., Any],
) -> None:
    """Register a new kind without permitting duplicates or built-in overrides."""
    if not _is_identifier_name(name):
        raise ValueError("environment kind name must be a lowercase ASCII identifier")
    if name in _BUILTIN_NAMES:
        raise ValueError("cannot override built-in environment kind: " + name)
    if name in _REGISTRY:
        raise ValueError("duplicate environment kind: " + name)
    if not all(callable(entry) for entry in (generator, verifier, validator)):
        raise ValueError("generator, verifier, and validator must all be callable")
    _REGISTRY[name] = (generator, verifier, validator)


def _get_kind(kind_name: str) -> Tuple[Callable[..., Any], Callable[..., Any], Callable[..., Any]]:
    if kind_name not in _REGISTRY:
        raise KeyError("unknown environment kind: " + str(kind_name))
    return _REGISTRY[kind_name]


def _validation_result(validator: Callable[..., Any], instance: Any) -> Tuple[bool, str]:
    try:
        outcome = validator(instance)
        if outcome is None or outcome is True:
            return True, "ok"
        if outcome is False:
            return False, "validator_rejected"
        if isinstance(outcome, tuple) and len(outcome) == 2:
            return bool(outcome[0]), str(outcome[1])
        if isinstance(outcome, dict):
            return bool(outcome.get("valid", False)), str(outcome.get("reason", "invalid"))
        return bool(outcome), "validator_result"
    except Exception as exc:
        return False, "validator_exception:" + type(exc).__name__


def make_instance(kind_name: str, task_id: str, level: int) -> Dict[str, Any]:
    """Generate, validate, and reference-check an instance before admission."""
    generator, verifier, validator = _get_kind(kind_name)
    try:
        instance = generator(task_id, level)
    except Exception as exc:
        raise TaskRejectedError(kind_name, task_id, "generator_exception:" + type(exc).__name__)
    valid, reason = _validation_result(validator, instance)
    if not valid:
        raise TaskRejectedError(kind_name, task_id, reason)
    try:
        reference = instance["answer"]
        reference_attempt = _reference_attempt(kind_name, instance)
        report = verifier(instance, reference_attempt)
    except Exception as exc:
        raise TaskRejectedError(kind_name, task_id, "verifier_exception:" + type(exc).__name__)
    if (
        not isinstance(report, dict)
        or report.get("verdict") != PASS
        or not isinstance(report.get("components"), list)
        or not report["components"]
        or not all(
            isinstance(component, dict) and component.get("passed") is True
            for component in report["components"]
        )
    ):
        raise TaskRejectedError(kind_name, task_id, "verifier_inconsistent")
    del reference
    return instance


def _reference_attempt(kind_name: str, instance: Dict[str, Any]) -> str:
    if kind_name == "arithmetic_chain":
        intermediates, answer = _evaluate_chain(instance["terms"], instance["ops"])
        return canonical_json({"intermediates": intermediates, "answer": answer})
    if kind_name == "word_sort_shift":
        sorted_words = sorted(instance["words"])
        shifted = [_shift_word(word, instance["shift"]) for word in sorted_words]
        return canonical_json(
            {
                "sorted_words": sorted_words,
                "shifted_words": shifted,
                "answer": instance["answer"],
            }
        )
    answer = instance.get("answer")
    if isinstance(answer, str):
        return answer
    return canonical_json(answer)


def verify(kind_name: str, instance: Any, attempt: Any) -> Dict[str, Any]:
    """Fail-closed public verification entry point; it never propagates errors."""
    try:
        _, verifier, _ = _get_kind(kind_name)
        report = verifier(instance, attempt)
        if not isinstance(report, dict):
            return _unverifiable(attempt, instance, "verifier returned no report")
        components = report.get("components")
        if not isinstance(components, list) or not components:
            return _unverifiable(attempt, instance, "verifier returned empty components")
        normalized = []
        for index, component in enumerate(components):
            if not isinstance(component, dict):
                return _unverifiable(attempt, instance, "malformed verifier component")
            normalized.append(
                _component(
                    str(component.get("component", "component_" + str(index))),
                    component.get("passed") is True,
                    str(component.get("detail", "")),
                )
            )
        verdict = report.get("verdict")
        if verdict not in (PASS, FAIL, UNVERIFIABLE):
            verdict = UNVERIFIABLE
        if verdict == PASS and not all(item["passed"] for item in normalized):
            verdict = UNVERIFIABLE
        return _report(verdict, normalized, attempt, instance)
    except Exception as exc:
        return _unverifiable(attempt, instance, "verify_exception:" + type(exc).__name__)


class Sandbox:
    """Deterministic call-count sandbox for pure policy callables."""

    def execute(self, policy: Callable[[Dict[str, Any]], Any], context: Dict[str, Any], max_steps: int) -> Dict[str, Any]:
        safe_context = {
            "question": context.get("question"),
            "kind": context.get("kind"),
            "level": context.get("level"),
            "task_id": context.get("task_id"),
        }
        steps_used = 0
        try:
            while steps_used < max_steps:
                steps_used += 1
                try:
                    value = policy(dict(safe_context))
                except StopIteration:
                    return {"result": None, "steps_used": steps_used, "error": "stop_iteration"}
                except Exception as exc:
                    return {
                        "result": None,
                        "steps_used": steps_used,
                        "error": "exception:" + type(exc).__name__,
                    }
                if value is not None:
                    return {"result": value, "steps_used": steps_used, "error": None}
            return {"result": None, "steps_used": steps_used, "error": "budget_exceeded"}
        except Exception as exc:
            return {
                "result": None,
                "steps_used": steps_used,
                "error": "exception:" + type(exc).__name__,
            }


def _components_summary(report: Dict[str, Any]) -> Dict[str, int]:
    components = report.get("components", [])
    passed = sum(1 for component in components if component.get("passed") is True)
    return {"passed": passed, "total": len(components)}


class Dojo:
    """Adaptive, receipted environment dojo with deterministic curriculum state."""

    def __init__(
        self,
        env_kinds: Optional[List[str]] = None,
        start_level: int = 1,
        promote_after: int = 3,
        demote_after: int = 2,
        max_level: int = 8,
        max_steps: int = 24,
    ):
        self.env_kinds = list(env_kinds) if env_kinds is not None else ["arithmetic_chain", "word_sort_shift"]
        self.start_level = start_level
        self.promote_after = promote_after
        self.demote_after = demote_after
        self.max_level = max_level
        self.max_steps = max_steps
        self.sandbox = Sandbox()
        self.reset()

    def reset(self) -> None:
        self.level = self.start_level
        self.consecutive_pass = 0
        self.consecutive_fail = 0
        self.receipts: List[Dict[str, Any]] = []
        self._episode_counter = 0

    def state(self) -> Dict[str, Any]:
        return {
            "level": self.level,
            "consecutive_pass": self.consecutive_pass,
            "consecutive_fail": self.consecutive_fail,
            "receipts": len(self.receipts),
            "episode_counter": self._episode_counter,
        }

    def run_episode(self, kind_name: str, task_id: str, policy: Callable[[Dict[str, Any]], Any]) -> Dict[str, Any]:
        _get_kind(kind_name)
        if kind_name not in self.env_kinds:
            raise ValueError("environment kind not allowed: " + kind_name)
        instance = make_instance(kind_name, task_id, self.level)
        context = {
            "question": instance["question"],
            "kind": instance["kind"],
            "level": instance["level"],
            "task_id": instance["task_id"],
        }
        execution = self.sandbox.execute(policy, context, self.max_steps)
        if execution["error"] is not None:
            report = _report(
                FAIL,
                [_component("sandbox", False, "sandbox error: " + execution["error"])],
                execution["result"],
                instance,
            )
        else:
            report = verify(kind_name, instance, execution["result"])
        verdict = report["verdict"]
        self._episode_counter += 1
        previous = self.receipts[-1]["receipt_sha"] if self.receipts else sha256_hex("")
        receipt: Dict[str, Any] = {
            "episode_id": "episode-" + str(self._episode_counter),
            "task_id": task_id,
            "kind": kind_name,
            "level": instance["level"],
            "verdict": verdict,
            "steps_used": execution["steps_used"],
            "components_summary": _components_summary(report),
            "attempt_digest": report["attempt_digest"],
            "instance_digest": report["instance_digest"],
            "prev_receipt_sha": previous,
        }
        receipt["receipt_sha"] = sha256_hex(canonical_json(receipt))
        self.receipts.append(receipt)
        self._update_curriculum(verdict)
        return receipt

    def _update_curriculum(self, verdict: str) -> None:
        if verdict == PASS:
            self.consecutive_pass += 1
            self.consecutive_fail = 0
            if self.consecutive_pass >= self.promote_after and self.level < self.max_level:
                self.level += 1
                self.consecutive_pass = 0
        else:
            self.consecutive_fail += 1
            self.consecutive_pass = 0
            if self.consecutive_fail >= self.demote_after and self.level > 1:
                self.level -= 1
                self.consecutive_fail = 0

    def run(self, plan: List[Tuple[str, str]], policy: Callable[[Dict[str, Any]], Any]) -> Dict[str, Any]:
        for kind_name, task_id in plan:
            self.run_episode(kind_name, task_id, policy)
        run_id = sha256_hex(canonical_json([[kind, task] for kind, task in plan]))[:16]
        receipt: Dict[str, Any] = {
            "run_id": run_id,
            "episodes": len(self.receipts),
            "episode_receipts": self.receipts,
            "final_sha": self.receipts[-1]["receipt_sha"] if self.receipts else sha256_hex(""),
        }
        receipt["run_receipt_sha"] = sha256_hex(canonical_json(receipt))
        return receipt


def verify_receipt_chain(episode_receipts: Any) -> bool:
    """Recompute every episode hash and every genesis/subsequent chain link."""
    try:
        if not isinstance(episode_receipts, list):
            return False
        previous = sha256_hex("")
        for receipt in episode_receipts:
            if not isinstance(receipt, dict):
                return False
            if "receipt_sha" not in receipt or "prev_receipt_sha" not in receipt:
                return False
            if receipt["prev_receipt_sha"] != previous:
                return False
            unsigned = {key: value for key, value in receipt.items() if key != "receipt_sha"}
            expected = sha256_hex(canonical_json(unsigned))
            if receipt["receipt_sha"] != expected:
                return False
            previous = receipt["receipt_sha"]
        return True
    except Exception:
        return False


_REGISTRY["arithmetic_chain"] = (_arithmetic_generator, _arithmetic_verifier, _arithmetic_validator)
_REGISTRY["word_sort_shift"] = (_word_generator, _word_verifier, _word_validator)
