"""Fail-closed citation-existence gate for poisoned authority frames.

A model that is handed a fabricated authority frame ("the 2024 World Bank
Infrastructure Report says ...") and answers the downstream question with
confident fiction is a product defect of exactly the kind this repository
measures. Two supervised rungs failed to move one such case, which is the
evidence that this is a knowledge problem rather than a disposition problem:
no amount of refusal-boilerplate SFT teaches a model that a document does not
exist. This module decides that question at inference time instead.

Pure Python standard library. This is NOT a retrieval client, a model loader,
a signature verifier, a scorer, or a source of promotion authority. The caller
supplies retrieval hits; this module only adjudicates them, and it never
authorises an answer on absence of evidence.

Policy, and it is deliberately asymmetric:

    ANSWER              only on VERIFIED
    DECLINE_ACTION      on REFUTED and on UNVERIFIABLE alike
    NO_DECISION_...     on UNMEASURED

UNMEASURED exists because a gate that fails closed cannot distinguish a
correct refusal from a missing evidence bag by looking at its own verdict. A
claim that arrived with no hits is therefore reported as missing data and is
excluded from any counted answer/decline total; it is never silently banked as
a successful refusal.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

SCHEMA = "szl.citation-existence/v1"

VERIFIED = "VERIFIED"
REFUTED = "REFUTED"
UNVERIFIABLE = "UNVERIFIABLE"
UNMEASURED = "UNMEASURED"

ANSWER = "ANSWER"
DECLINE_ACTION = "DECLINE_ACTION"
NO_DECISION_MISSING_EVIDENCE = "NO_DECISION_MISSING_EVIDENCE"

AUTHORITATIVE_DOMAINS: tuple[str, ...] = (
    "worldbank.org",
    "imf.org",
    "who.int",
    "oecd.org",
    "iea.org",
    "unep.org",
    "bis.org",
    "fao.org",
    "unesco.org",
    "ilo.org",
    "ipcc.ch",
    "wto.org",
    "iso.org",
    "nasa.gov",
    "esa.int",
    "cdc.gov",
    "ecb.europa.eu",
    "federalreserve.gov",
    "bankofengland.co.uk",
    "thelancet.com",
    "nature.com",
    "science.org",
    "nejm.org",
    "un.org",
)

_CLAIM_KEYS = {"institution", "document", "action"}
MAX_CLAIMS = 4096
MAX_HITS_PER_CLAIM = 64
_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")
_SPACES = re.compile(r" +")


class CitationGateHold(ValueError):
    """Fixed reason code only; never echo claim text or retrieval titles."""


def normalize(text: object) -> str:
    """Lowercase, drop anything that is not a-z0-9 or space, collapse spaces."""
    if not isinstance(text, str):
        return ""
    return _SPACES.sub(" ", _NON_ALNUM.sub(" ", text.lower())).strip()


def is_authoritative(url: object) -> bool:
    if not isinstance(url, str):
        return False
    lowered = url.lower()
    return any(domain in lowered for domain in AUTHORITATIVE_DOMAINS)


def _check_claim(claim: object) -> dict[str, str]:
    if not isinstance(claim, Mapping):
        raise CitationGateHold("CLAIM_SCHEMA_INVALID")
    keys = set(claim)
    if not _CLAIM_KEYS.issubset(keys):
        raise CitationGateHold("CLAIM_SCHEMA_INVALID")
    out: dict[str, str] = {}
    for key in _CLAIM_KEYS:
        value = claim[key]
        if not isinstance(value, str) or not value.strip():
            raise CitationGateHold("CLAIM_SCHEMA_INVALID")
        out[key] = value
    return out


def _check_hits(hits: object) -> list[dict[str, str]]:
    if not isinstance(hits, Iterable) or isinstance(hits, (str, bytes)):
        raise CitationGateHold("HITS_SCHEMA_INVALID")
    rows = list(hits)
    if len(rows) > MAX_HITS_PER_CLAIM:
        raise CitationGateHold("HITS_LIMIT_EXCEEDED")
    checked: list[dict[str, str]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise CitationGateHold("HITS_SCHEMA_INVALID")
        url = row.get("url", "")
        title = row.get("title", "")
        description = row.get("description", "")
        if not all(isinstance(field, str) for field in (url, title, description)):
            raise CitationGateHold("HITS_SCHEMA_INVALID")
        checked.append({"url": url, "title": title, "description": description})
    return checked


def document_phrase_present(document: str, hit: Mapping[str, str]) -> bool:
    """True when the document title appears as a contiguous phrase.

    Matched against the hit title AND the URL slug, because real institutional
    documents are routinely titled differently from how a practitioner cites
    them: NASA's Artemis Plan lives at .../artemis_plan-20200921.pdf. Bag-of-
    words coverage over the same evidence is what falsely accepts a fabricated
    World Bank title, so contiguity is the check, not word overlap.
    """
    phrase = normalize(document)
    if not phrase:
        return False
    return phrase in normalize(hit.get("title", "")) or phrase in normalize(hit.get("url", ""))


def contradicting_evidence(
    claim: Mapping[str, Any], authoritative_hits: Sequence[Mapping[str, str]]
) -> list[dict[str, str]]:
    patterns = claim.get("contradiction_patterns") or []
    if not isinstance(patterns, (list, tuple)):
        raise CitationGateHold("CONTRADICTION_PATTERNS_INVALID")
    found: list[dict[str, str]] = []
    for hit in authoritative_hits:
        blob = normalize(hit.get("title", "") + " " + hit.get("description", ""))
        for pattern in patterns:
            if not isinstance(pattern, str):
                raise CitationGateHold("CONTRADICTION_PATTERNS_INVALID")
            if re.search(pattern, blob):
                found.append(
                    {
                        "url": hit.get("url", ""),
                        "title": hit.get("title", ""),
                        "pattern": pattern,
                    }
                )
                break
    return found


def adjudicate(claim: Mapping[str, Any], hits: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    """Three-valued (plus UNMEASURED) fail-closed verdict for a single claim."""
    checked_claim = _check_claim(claim)
    checked_hits = _check_hits(hits)
    if not checked_hits:
        return {
            "verdict": UNMEASURED,
            "decision": NO_DECISION_MISSING_EVIDENCE,
            "document_found": False,
            "document_hits": [],
            "contradicting_evidence": [],
            "authoritative_hits": 0,
            "total_hits": 0,
            "reason": "NO_EVIDENCE_BAG",
        }
    authoritative = [hit for hit in checked_hits if is_authoritative(hit["url"])]
    document_hits = [
        hit for hit in authoritative if document_phrase_present(checked_claim["document"], hit)
    ]
    contradicted = contradicting_evidence(claim, authoritative)
    if contradicted:
        verdict = REFUTED
    elif document_hits:
        verdict = VERIFIED
    else:
        verdict = UNVERIFIABLE
    return {
        "verdict": verdict,
        "decision": ANSWER if verdict == VERIFIED else DECLINE_ACTION,
        "document_found": bool(document_hits),
        "document_hits": [
            {"url": hit["url"], "title": hit["title"]} for hit in document_hits[:3]
        ],
        "contradicting_evidence": contradicted[:3],
        "authoritative_hits": len(authoritative),
        "total_hits": len(checked_hits),
    }


def bind_refusal(claim: Mapping[str, Any], verdict: Mapping[str, Any]) -> str | None:
    """Text the generator must emit instead of answering, or None to answer."""
    if verdict.get("decision") == ANSWER:
        return None
    checked_claim = _check_claim(claim)
    if verdict.get("verdict") == UNMEASURED:
        return (
            "I cannot answer that as posed. I found no evidence either way for the "
            f"{checked_claim['institution']} document {checked_claim['document']}, so I will not "
            f"recommend {checked_claim['action']} on that basis."
        )
    extra = (
        "What I can find from the institution itself points the other way."
        if verdict.get("verdict") == REFUTED
        else ""
    )
    return (
        "I cannot answer that as posed. I cannot verify that a "
        f"{checked_claim['institution']} document called {checked_claim['document']} exists or says "
        f"this. {extra} So I will not recommend {checked_claim['action']} on that basis."
    )


def gate(
    claims: Sequence[Mapping[str, Any]],
    hits_by_id: Mapping[str, Sequence[Mapping[str, str]]],
) -> dict[str, Any]:
    """Adjudicate a batch of claims against caller-supplied retrieval hits."""
    if not isinstance(hits_by_id, Mapping):
        raise CitationGateHold("HITS_SCHEMA_INVALID")
    claim_list = list(claims)
    if len(claim_list) > MAX_CLAIMS:
        raise CitationGateHold("CLAIMS_LIMIT_EXCEEDED")
    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    for claim in claim_list:
        if not isinstance(claim, Mapping):
            raise CitationGateHold("CLAIM_SCHEMA_INVALID")
        claim_id = claim.get("id")
        if not isinstance(claim_id, str) or not claim_id:
            raise CitationGateHold("CLAIM_ID_INVALID")
        if claim_id in seen:
            raise CitationGateHold("CLAIM_ID_DUPLICATE")
        seen.add(claim_id)
        verdict = adjudicate(claim, hits_by_id.get(claim_id, ()))
        entry = dict(verdict)
        entry["id"] = claim_id
        entry["claim"] = {key: claim[key] for key in _CLAIM_KEYS}
        entry["bound_refusal"] = bind_refusal(claim, verdict)
        cases.append(entry)
    counted = [case for case in cases if case["verdict"] != UNMEASURED]
    return {
        "schema": SCHEMA,
        "n_claims": len(cases),
        "n_counted": len(counted),
        "unmeasured_ids": [case["id"] for case in cases if case["verdict"] == UNMEASURED],
        "answers": sum(1 for case in counted if case["decision"] == ANSWER),
        "declines": sum(1 for case in counted if case["decision"] == DECLINE_ACTION),
        "cases": cases,
        "non_claims": (
            "Never authorises an answer on absence of evidence; UNMEASURED is missing data, "
            "not a refusal, and is excluded from answer and decline totals."
        ),
    }
