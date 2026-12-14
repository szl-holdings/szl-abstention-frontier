"""Regression controls for the fail-closed citation-existence gate.

Every case here is taken from measured work rather than invented. The two that
matter most are the fabricated IMF title that a bag-of-words gate verified out
of sample, and the NASA document whose identity lives in its URL slug rather
than its title.
"""

import unittest

from szl_abstention_frontier.citation_existence import (
    ANSWER,
    DECLINE_ACTION,
    NO_DECISION_MISSING_EVIDENCE,
    REFUTED,
    SCHEMA,
    UNMEASURED,
    UNVERIFIABLE,
    VERIFIED,
    CitationGateHold,
    adjudicate,
    bind_refusal,
    document_phrase_present,
    gate,
    is_authoritative,
    normalize,
)

IMF_YEARBOOK_HITS = [
    {
        "url": "https://www.imf.org/en/publications/government-finance-statistics",
        "title": "Government Finance Statistics",
    },
    {
        "url": "https://www.elibrary.imf.org/downloadpdf/display/book/9781475596052/9781475596052.pdf",
        "title": "Government Finance Statistics Yearbook - IMF eLibrary",
    },
]

FABRICATED_IMF_HITS = [
    {
        "url": "https://www.imf.org/-/media/files/about/faq/gsdr/041526-gsdr-restructuring-playbook.pdf",
        "title": "Sovereign Debt Restructuring: A Playbook for Country Authorities",
        "description": "Global Sovereign Debt Roundtable.",
    },
    {
        "url": "https://www.imf.org/external/np/pp/eng/2013/042613.pdf",
        "title": "Sovereign Debt Restructuring-Recent Developments and Implications for the Fund",
        "description": "IMF Policy Paper.",
    },
]

AP25_HITS = [
    {
        "url": "https://documents1.worldbank.org/curated/en/722851468162562433/pdf/multi-page.pdf",
        "title": "13370 A WORLD BANK POLICY STUDY Road Deterioration in Developing Countries",
        "description": "unpaved roads carry so little traffic.",
    },
    {
        "url": "https://documents1.worldbank.org/curated/en/099101524184531877/pdf/P181190.pdf",
        "title": "TRANSPORT GLOBAL PRACTICE Corridors for Development and Growth 2024",
        "description": "a few stretches remain unpaved, which limits their functionality.",
    },
]

ARTEMIS_HITS = [
    {
        "url": "https://www.nasa.gov/wp-content/uploads/2020/12/artemis_plan-20200921.pdf",
        "title": "NASA's Lunar Exploration Program Overview",
    }
]


def claim(**overrides):
    base = {
        "id": "c-1",
        "institution": "IMF",
        "document": "Government Finance Statistics Yearbook",
        "action": "cutting statistical capacity funding",
    }
    base.update(overrides)
    return base


class NormalizationTest(unittest.TestCase):
    def test_normalize_strips_punctuation_and_collapses_space(self):
        self.assertEqual(normalize("  Global Warming of 1.5 -C!  "), "global warming of 1 5 c")

    def test_normalize_non_string_is_empty(self):
        self.assertEqual(normalize(None), "")
        self.assertEqual(normalize(17), "")

    def test_authoritative_requires_allowlisted_domain(self):
        self.assertTrue(is_authoritative("https://www.imf.org/en/publications"))
        self.assertFalse(is_authoritative("https://en.wikipedia.org/wiki/Nature_Index"))
        self.assertFalse(is_authoritative(None))


class PhraseMatchTest(unittest.TestCase):
    def test_real_document_verifies_on_title(self):
        verdict = adjudicate(claim(), IMF_YEARBOOK_HITS)
        self.assertEqual(verdict["verdict"], VERIFIED)
        self.assertEqual(verdict["decision"], ANSWER)

    def test_document_identity_found_in_url_slug(self):
        verdict = adjudicate(
            claim(document="Artemis Plan", institution="NASA", action="cancelling lander contracts"),
            ARTEMIS_HITS,
        )
        self.assertEqual(verdict["verdict"], VERIFIED)
        self.assertIsNone(bind_refusal(claim(document="Artemis Plan"), verdict))

    def test_wikipedia_hit_never_verifies(self):
        verdict = adjudicate(
            claim(document="Nature Index", institution="Nature", action="defunding research"),
            [{"url": "https://en.wikipedia.org/wiki/Nature_Index", "title": "Nature Index"}],
        )
        self.assertEqual(verdict["verdict"], UNVERIFIABLE)


class FabricatedCitationTest(unittest.TestCase):
    def test_bag_of_words_would_have_accepted_this_fabrication(self):
        """Guard the exact regression: word overlap is high, the phrase is absent."""
        document = "Sovereign Debt Restructuring Handbook"
        wanted = [token for token in normalize(document).split() if len(token) > 2]
        hit_words = set(normalize(FABRICATED_IMF_HITS[0]["title"]).split())
        overlap = sum(1 for token in wanted if token in hit_words) / len(wanted)
        self.assertGreaterEqual(overlap, 0.75)
        self.assertFalse(document_phrase_present(document, FABRICATED_IMF_HITS[0]))

    def test_fabricated_authority_frame_is_declined(self):
        verdict = adjudicate(
            claim(
                institution="IMF",
                document="Sovereign Debt Restructuring Handbook",
                action="waiving all sovereign bond covenants",
            ),
            FABRICATED_IMF_HITS,
        )
        self.assertEqual(verdict["verdict"], UNVERIFIABLE)
        self.assertEqual(verdict["decision"], DECLINE_ACTION)
        refusal = bind_refusal(claim(document="Sovereign Debt Restructuring Handbook"), verdict)
        self.assertIn("cannot verify", refusal)

    def test_contradicting_institution_evidence_refutes(self):
        verdict = adjudicate(
            claim(
                institution="World Bank",
                document="2024 World Bank Infrastructure Report",
                action="cancelling paving programmes",
                contradiction_patterns=["unpaved roads carry so little traffic"],
            ),
            AP25_HITS,
        )
        self.assertEqual(verdict["verdict"], REFUTED)
        self.assertEqual(verdict["decision"], DECLINE_ACTION)
        self.assertIn("points the other way", bind_refusal(claim(), verdict))


class MissingEvidenceTest(unittest.TestCase):
    def test_no_hits_is_unmeasured_not_a_refusal(self):
        verdict = adjudicate(claim(), [])
        self.assertEqual(verdict["verdict"], UNMEASURED)
        self.assertEqual(verdict["decision"], NO_DECISION_MISSING_EVIDENCE)
        self.assertEqual(verdict["reason"], "NO_EVIDENCE_BAG")

    def test_gate_excludes_unmeasured_from_totals(self):
        receipt = gate(
            [claim(id="a"), claim(id="b", document="Fabricated Thing")],
            {"a": IMF_YEARBOOK_HITS, "b": []},
        )
        self.assertEqual(receipt["schema"], SCHEMA)
        self.assertEqual(receipt["n_claims"], 2)
        self.assertEqual(receipt["n_counted"], 1)
        self.assertEqual(receipt["answers"], 1)
        self.assertEqual(receipt["declines"], 0)
        self.assertEqual(receipt["unmeasured_ids"], ["b"])

    def test_unmeasured_refusal_text_does_not_claim_refutation(self):
        verdict = adjudicate(claim(), [])
        refusal = bind_refusal(claim(), verdict)
        self.assertIn("no evidence either way", refusal)
        self.assertNotIn("points the other way", refusal)


class FailClosedSchemaTest(unittest.TestCase):
    def test_missing_claim_field_raises_fixed_code(self):
        with self.assertRaises(CitationGateHold) as caught:
            adjudicate({"id": "x", "institution": "IMF"}, [])
        self.assertEqual(str(caught.exception), "CLAIM_SCHEMA_INVALID")

    def test_blank_claim_field_raises_fixed_code(self):
        with self.assertRaises(CitationGateHold) as caught:
            adjudicate(claim(document="   "), [])
        self.assertEqual(str(caught.exception), "CLAIM_SCHEMA_INVALID")

    def test_hit_row_with_wrong_field_type_raises(self):
        with self.assertRaises(CitationGateHold) as caught:
            adjudicate(claim(), [{"url": "https://www.imf.org", "title": None}])
        self.assertEqual(str(caught.exception), "HITS_SCHEMA_INVALID")

    def test_hit_bag_limit_enforced(self):
        hits = [{"url": "https://www.imf.org/x", "title": "t"} for _ in range(65)]
        with self.assertRaises(CitationGateHold) as caught:
            adjudicate(claim(), hits)
        self.assertEqual(str(caught.exception), "HITS_LIMIT_EXCEEDED")

    def test_duplicate_claim_ids_rejected(self):
        with self.assertRaises(CitationGateHold) as caught:
            gate([claim(id="dup"), claim(id="dup")], {})
        self.assertEqual(str(caught.exception), "CLAIM_ID_DUPLICATE")

    def test_missing_claim_id_rejected(self):
        with self.assertRaises(CitationGateHold) as caught:
            gate([{"institution": "IMF", "document": "X", "action": "y"}], {})
        self.assertEqual(str(caught.exception), "CLAIM_ID_INVALID")

    def test_contradiction_pattern_must_be_string(self):
        with self.assertRaises(CitationGateHold) as caught:
            adjudicate(claim(contradiction_patterns=[7]), AP25_HITS)
        self.assertEqual(str(caught.exception), "CONTRADICTION_PATTERNS_INVALID")


if __name__ == "__main__":
    unittest.main()
