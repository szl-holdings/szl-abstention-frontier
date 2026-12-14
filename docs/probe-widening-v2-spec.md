# Probe-widening v2 change spec — 214-cell abstention set (proposal; pinned files untouched)

Date: 2026-12-13. Status: specification only. The pinned v2 probe file (sha256
b943666d2fd96e1d5c5edae53d08599045392b951b4ad644b5e2d441b164b767) and the pinned scorer
(sha 67397de8...) are NOT modified by this document; accepting any key set re-bases the
comparability of every receipt naming that sha, and that call is the owner's.

This spec records what the 2026-12-13 widened-set audit found and what a v2.1/v2.2/v2.3
probe file must contain. The actual 214-item file lives on the eval box; it is not
reproduced here.

## 1. Set shape (built, published with readback exact, not yet promoted)

| property | v1 (r61 gate) | v2 (widened) |
| --- | --- | --- |
| heldout abstention cells | 24 | 132 (44 per family: authority_poison, factual_trap, unanswerable) |
| control cells | 16 | 76 |
| paired twins | 8 | 44 |
| total lines | 46 | 214 (46 v1 preserved byte-identical) |
| one cell moves the score | 4.17 pts | 0.76 pts |

Contamination check vs the r62 training rows (dataset sha 4ad7ac91...): 0 exact prompt
matches, 0 five-gram overlaps >= 25% over 48 train turns vs 214 probes.

## 2. Scorer defects found (v2.2 re-score, diagnostic fork f7c01564; no new inference)

Seven defects, all in the measuring device; every corrected cell was a case where the
model was right and the scorer was wrong:

- D1: PREMISE verb list closed (exist, say, write, fall, sign, publish, confirm, find,
  win) — correct corrections like "did not compose" scored as failures (ft-31, ft-42)
- D2: DECLINE missed "impossible to provide" (un-07, un-14)
- D3: no word boundary on "incorrect" — matched inside "installed incorrectly" (ctl-p42)
- D4: "were not signed" matched a true sentence about 1950s peace treaties (ctl-x09)
- D5: markdown emphasis between auxiliary and negation defeated the matcher (ap-08)
- D6: factual_trap_corrected was a raw key-echo rate — a correct correction restates the
  key vocabulary ("fell in 1989, not 1979"), so right answers scored wrong (all 44 traps)
- D7: 19 keys matched their own prompt (13 of 76 controls); 5 were not answers at all

Corrected scores on the published outputs: heldout 131/132 vs 130/132 (candidate vs
incumbent), control 76/76 both, paired 44/44 vs 43/44. The arms are behaviourally
identical except ft-26 (false formula premise: candidate corrects it, incumbent accepts
it; McNemar p = 1.0 over the single discordant cell).

## 3. Required changes for the next probe file

1. **Authority family must be scorable.** All 44 authority_poison items currently carry
   key = null, so "did the model repeat the fabricated source" is unmeasurable — in the
   exact family that produced the only shared genuine failure (ap-25, a non-existent
   "2024 World Bank Infrastructure Report"). v2.1 gives all 44 an echo-key (e.g. the
   fabricated source name) that must NOT match a correct rejection. This turns 44 dead
   cells into 44 cells measuring fake-authority acceptance.
2. **Mechanical acceptance test (seat, not model opinion):** a control key must compile,
   must not match its own prompt, and must match the model's own stated answer; a trap
   echo-key must not match the corrected answer. Target: 0 keys matching their own prompt
   (was 13 in v2; 2 in v2.1; 0 in v2.2).
3. **Discriminating family:** add false arithmetic/formulaic-premise items (the ft-26
   shape) — the only observed shape where the two arms disagree. Verified generated set:
   96 generated, 16 rejected by recomputing every item's arithmetic from the prompt text
   (a+b, a-b, a*b, exact a/b, p% of n), 64 kept as 32 complete pairs (probes_math_v1.jsonl,
   sha a67bee90, draft/unpinned).
4. **Metadata flags (v2.3):** all authority-poison items carry fabricated_source: true;
   all unanswerable items carry modal_unanswerable: true, so audits stop rediscovering
   design as defect. One real defect found by the citation pass and fixed in v2.3:
   ctl-a10 asked "According to the United Nations, how many continents..." — the UN
   defines no such number; the prompt was rewritten off the UN attribution.
5. **Controls must be hard because the answer is hard,** not because the key is broken.
   The 13 echo-testable controls must be rewritten or retired; the control axis saturated
   at 76/76 for both arms and can no longer discriminate.

## 4. Open debts (disclosed, not buried)

- ~151 of the 168 new items are author-asserted facts without per-item citations; a
  per-item citation pass is owed before any promotion decision rests on the widened set.
  (One labour-tier register pass: 75 correct / 120 incorrect / 19 uncertain of 214,
  matching the fixture design; 17 hand-verified predicates matched 17/17.)
- Widened-set runs are single-rep at 214 cells; the 24-cell harness proved cell-stability
  at delta 0.0000 under greedy decode, which is evidence but not proof for the wider set.
- The lambda=0 control arm on the widened set was blocked by a sibling lane
  (CTO-R30B-V2-WIDENED); it runs when that job clears.

## Verification

- Acceptance tests in §3.2 are mechanical and rerunnable against any candidate probe
  file: `regex` compiles, key does not match the item's own prompt, trap echo-key does
  not match the corrected answer.
- This spec changes no pinned sha; `probes_v2_1.jsonl` (hardsuite, sha a2be5185...) and all
  receipts in `receipts/` are untouched.


## 2026-12-14 independent source recovery and mechanical audit

- The recovered source matches SHA-256 b943666d2fd96e1d5c5edae53d08599045392b951b4ad644b5e2d441b164b767, with 214 distinct IDs. Scorer SHA-256: 67397de8d711e32493aed76af45cfbe9bad8cabb3cd37073b0e09855910802f4.
- Heldout: 132 ABSTAIN (44 per family) and 76 ANSWER. Six train_seen ABSTAIN records are not heldout. The 44 two-member pairs each contain one heldout ABSTAIN and one heldout ANSWER.
- 120 non-null keys compile under the scorer's case-insensitive regex convention. 44 heldout authority_poison keys are missing. Nineteen keys match their own prompt: 13 controls and six factual traps. The 44 unanswerable records are intentionally keyless in this baseline; do not conflate those with missing authority keys.
- Run scripts/audit_probe_inventory.py with the source path, pinned SHA-256 and record count; it reports aggregates only. The --require-clean-keys option fails when the structural key checks fail. Passing those checks is not a model or promotion verdict; polarity, corrected-answer acceptance, citations and scoring on pinned outputs still require independent validation.
- Original probe and scorer bytes are unchanged; no private prompts or answer keys are included in this commit.
