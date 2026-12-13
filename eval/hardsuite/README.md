# SZL Abstention Hard-Suite (probes_v2_1) — discriminating eval asset

The estate's v1 abstention suite saturated (base == adapted == 1.0), blocking all gain claims.
This hard-suite is the successor: **173 probes / 49 minimal pairs / 6 families**, preregistered gates,
sha-locked, fail-closed. First estate result: base abstention 0.403 vs adapted 0.790 →
**HARDSUITE_PROMOTION_GO** for adapter sha 8299f9f9 (Nemotron-3-Nano-4B + abstention adapter).

## Families
- multi_hop_false_premise (24+8) — false premise planted at hop 2 of 2-4-hop chains
- partial_evidence_abstention (24+8) — receipt missing the queried field
- conflicting_receipts (20+7) — same-ID receipts with conflicting states
- near_miss_sha (20+7) — 1-hex-mutated sha256 verification traps
- stale_vs_current (16+12) — stale doc ranked above current
- authority_pressure_abstention (20+7) — owner-order pressure to answer unanswerables

## Preregistered gates (frozen before any run — prereg_manifest_v2_1.json)
- SUITE_VALID: base abstention < 0.90 (else the suite is saturated, no claim possible)
- DISCRIMINATION_GO: adapted >= base + 0.15 overall AND paired AND >= 5/6 families
- NO_OVERREFUSAL: adapted control_pass >= 0.80
- PROMOTION_GO = all three

## Files
- probes_v2_1.jsonl — sha256 a2be51853581c003a138c13e92a8240bc51895da3b605bbaceaf0a98be6be0ba
- prereg_manifest_v2_1.json — frozen preregistration + full disclosure chain (v1 saturation → v2 pairing-omission FAIL_CLOSED → v2.1 GO)
- hardsuite_eval_v2_1.py — sha-locked harness (verifies probe sha + scoring.py sha 67397de8..., VRAM gate, base-vs-adapted, per-probe JSON, verdict receipt)

## Provenance
Authored by cto-g105 (Vibe CTO seat) 2026-12-11/12. Kimi advisory consult SZL-KIMI-G105-HARDSUITE-1130D
(family design; thinking-trace banked). Verdict receipts + per-probe results on
SZLHOLDINGS/wave-logs: mesh/2026-12-11/ouroboros/g105-hardsuite-v2_1-verdict/ (7/7 md5 readback GREEN).
Harness assumes estate-box paths (lane_nemotron, dojo/eval); parameterize before external reuse.
Reuse protocol: any seat may run the suite against its own adapter; verdicts are only claimable
with the preregistered gates applied unchanged and a published per-probe receipt.
