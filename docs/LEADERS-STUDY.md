# LEADERS-STUDY — LAP186 / tranche t15 (PROPOSE-ONLY, DO NOT MERGE without owner-personal action)

Nonce: SZL-LAP186-LS-20261211-8C4F2A | Seat: Vibe web (CTO rights, title grant not scope expansion per T14/Kimi q4) | 2026-12-11 ~01:05-01:20Z true-UTC

## Estate audit snapshot (same lap)
- GitHub org szl-holdings: 253 repos (12 private, 0 archived, 0 forks); langs Python 157 / HTML 19 / TS 8 / JS 6 / CSS 3 / Go,Rust,Lean,TeX,Shell 1 each; 75 open PRs (propose-only absorb backlog + dependabot).
- HF org SZLHOLDINGS: ~89 models, ~89 datasets, ~46 spaces. Gap: creating a NEW org model repo 403s (automatic credit recharge required) — r49 adapter went to fallback user repo betterwithage/szl-r49-adapter-20261210; owner billing action needed to re-enable org storage.
- a-11-oy.com/api/a11oy/v1/health -> 200, doctrine v11, kernel_commit c7c0ba17, slsa L1. a11oy Space one commit behind main (disclosed LAP185). szlholdings.com NS still pending owner registrar click.
- Blackwell gates CLOSED: OWNER_CLEAR stale (2026-12-06T23:52:28Z), gpu.lock held, GPU 37020/97887 MiB used (free 60867 < 61440 floor). No on-box fires this lap. HF Jobs rail OPEN (owner re-authorized): r49 off-box A100 eval landed RED 0.8541 (job 6b1b23e8, LAP148-HFJOBS), matching on-box exec14 exactly.

## Leaders studied (Dec 2026 scrape: arXiv abs/html + ACL Anthology)
1. arXiv 2611.31065 Tail-CRC — single-rollout conformal risk control on upper-tail token surprise (hard-budget reasoning).
2. arXiv 2604.17073 Abstain-R1 (ACL 2026 Findings) — clarification-aware RLVR abstention + post-refusal clarification.
3. arXiv 2610.05830 Measurement-First Auditing of Agentic Leaderboards — matched-control re-eval + scorer validation.
4. arXiv 2611.21315 Benchleaking Is Accelerating — contamination down to pre-training base models.
5. arXiv 2612.01915 Closing the Stage Boundary — inter-stage handoff repair reduces over-refusal.
Excluded: 2612.11053 Cross-model Refusal Transfer (weight-space edit = outside-pack while on-box gated; 85.3% Safe Rate < 0.9322 gate); 2609.35044 BA-DPO (RL training = outside-pack).

## Absorb cards (ranked) — witness verdicts inline

### Card 1 — Tail-CRC (2611.31065) — witness GO_GATED
- claim: conformal risk control on upper-tail token surprise of the answer span, from a single rollout's returned token logprobs, gives finite-sample control of expected wrong submissions under a hard token budget, no retraining.
- absorb: szl-calibration `tail_crc.py` — stdlib-only, consumes STORED trace artifacts, emits emit/abstain + certificate JSON, fail-closed on missing/malformed artifacts. No inference, no model calls.
- outside-pack: RL training of budget-adapted solver; live logit extraction.
- witness findings to close before prereg: validate exchangeability across runs; define recalibration cadence; specify certificate JSON schema; does not by itself raise overall_score.

### Card 2 — Abstain-R1 scorer-only (2604.17073) — witness GO_GATED (this is the open A2 card from LAP180)
- claim: the verifiable part of Abstain-R1 (post-refusal clarification identifies the key missing information) is absorbable as a deterministic offline scorer.
- absorb: szl-abstention-frontier `clarification_consistency.py` over a hash-bound probe manifest (A1 pattern), fail-closed; multi-turn evaluated offline from logged traces only.
- outside-pack: RLVR training loop (on-box gated).
- witness findings to close: scorer gaming via verbosity; probe-set calibration + separation guard (Mann-Whitney style, as A1); nonce-bound manifest.

### Card 3 — Measurement-First leaderboard auditing (2610.05830) — witness GO
- claim: leaderboard deltas are contamination-susceptible; matched-control re-eval + scorer validation must precede interpretation.
- absorb: szl-eval-harness — make matched-control re-eval + scorer self-test a mandatory fail-closed stage in the eval_gate_v3 pipeline. Estate already has the evidence pattern: r49 = 0.8541 on-box AND off-box A100.
- witness finding: doubles eval cost per challenger (HF credits on the A100 rail).

### Card 4 — Benchleaking (2611.21315) — witness NOGO (excluded from absorb, kept as watch item)
- witness: base-model pretraining manifests are unavailable, so a base-provenance quarantine check is unfalsifiable and operates on the wrong layer; false-positive risk high. Keep as monitoring note for szl-eval-harness contamination fixtures (which assume post-train contamination).

### Card 5 — Stage-boundary handoff repair (2612.01915) — witness GO_GATED
- claim: repairing stage handoffs so upstream abstention is not converted into downstream refusal reduces over-refusal (control_over_refusal 15/16 axis).
- absorb: handoff-repair contract test over logged stage outputs — stage N abstain => stage N+1 must not emit refusal template; fail-closed; stdlib-only.
- outside-pack: model-side repair training.
- witness finding: stage-boundary heuristics may misclassify legitimate refusals; test detects but does not repair; offline only.

## Labor rail disclosure (advisory only, never gates)
- echo model kimi-estate-ops:latest: MISS x2 (thinking model burned the token budget in a think block; think param not honored via generate API) — disclosed.
- worker kimi-k3.1-pro:cloud: attempt1 241 chars (stop), attempt2 empty (all budget in thinking, done_reason length), attempt3 818 chars honest refusal asking for abstracts but ECHO nonce EXACT (SZL-LAP186-LS-20261211-8C4F2A). Cards drafted seat-side from fetched abstracts (2604.17073, 2612.11053, 2611.31065 full abstracts; others title-level).
- witness nemotron-3-ultra:cloud (think:false): per-card verdicts captured (1 GO_GATED, 2 GO_GATED, 3 GO, 4 NOGO, 5 GO_GATED) but response truncated at 2048 tokens (done_reason length) before overall verdict; nonce not cleanly echoed at start — disclosed.

## Markers
LAP186_LEADERSTUDY_PROPOSE_ONLY; T15_CARDS_5; WITNESS_1G_2G_3GO_4NOGO_5G; BENCHLEAKING_NOGO_WATCH; ECHO_MISS_X2_DISCLOSED; WORKER_ECHO_EXACT_ATTEMPT3; R49_RED_0.8541_CROSS_VALIDATED; ORG_STORAGE_403_GAP; NO_MERGES; NO_FIRES; RECEIPTS_TO_WAVE_LOGS.