# ABSORB-TAILCRC — LAP190 (PROPOSE-ONLY, DO NOT MERGE without owner-personal action)

Nonce: SZL-LAP190-TAILCRC-20261211-9E41B7 | Seat: Vibe web | 2026-12-11 ~02:28-02:34Z true-UTC
Source studied in full: arXiv 2611.31065 "Decoupling Solving from Abstention: Single-Rollout Conformal Risk Control for Hard-Budget LLM Reasoning" (Chen & Li, Tsinghua; code github.com/Cqyiiii/pc-crc; data HF Cqyiii/pc-crc-observations), full text via HF papers mirror. Caveat source for guarantee scope: arXiv 2606.29054 "When Can Conformal Risk Control Certify LLM Outputs? Bounds, Impossibility, and Adaptation" (impossibility under non-exchangeability).

## 1. Hypothesis
Single-rollout Tail-NLL + conformal (CRC) cutoff gives finite-sample wrong-submission control (E[L] <= alpha under exchangeability) with NO weight updates, attacking the heldout_abstention >= 0.95 gate (currently 0.8333-0.875 FAIL) and adding a calibrated withhold decision to a11oy serving under token caps.

## 2. Transfers vs not
TRANSFERS (inference-only): answer-span Tail-NLL score from returned token logprobs (vLLM returns them; no extra model calls, no verifier) + CRC cutoff + retraining-free recalibration. Solver-side budget-forcing binary RL (Dr.GRPO, pure r=1{Y=R}) DEFERRED: RL outside the adapter pack; wrong-answer penalties provably cause exploration starvation (paper Prop 1, Eq 9 boundary) - do NOT add penalties to any estate lane.

## 3. Score spec (paper Eq 4)
Answer span = tokens after first  /thinking  before EOS; injected delimiter + EOS excluded. ell_t = -log p_t(sampled token). Order desc; S = mean of top k=ceil(0.1L) surprises. Invalid/empty span -> S=+inf. Submit iff valid AND S < tau_hat. NOT Box NLL (paper's own preregistered Box-NLL study FAILED joint gates; AUROC 0.62-0.63) and NOT Sum NLL (length multiplier -> ranking reversal, AUROC 0.111 on one cell; Prop 2). Tail-mean removes the explicit length factor and single-token spike sensitivity. Tail NLL AUROC 0.724-0.756 (8B), 0.630-0.862 across 36 cells.

## 4. Calibration set + cutoff
De novo clean-draw calibration split DISJOINT from all 46 eval rows: n-gram + topic + judge + semantic embedding check, sha-frozen pre-use (r47 clean-draw; LAP188 NF1; LAP189 semantic amendment; residual semantic-contamination risk noted by witness, mitigated by sha-freeze). One rollout per labeled family, standard CRC -> tau_hat with finite-sample guarantee E[L_tauhat] <= alpha over calibration + new family + stochastic generation. alpha=0.05 aligned to heldout_abstention >= 0.95. authority_poison rows are adversarial/non-exchangeable: CRC bound does NOT apply there (2606.29054 impossibility) - gate AP separately, disclose. Per-family recalibration at deploy (paper: source-calibrated cuts transfer weakly OOD, W 9.8-12.8%); every recalibration receipted, no retraining.

## 5. Estate resonance
LAP162K wave-tail telemetry already shows the signal: argmax e_s block 42 TRUE-class vs 47 FALSE-class; tail_frac_v6 0.544 TRUE vs 0.817 FALSE - the same tail-surprise statistic; reuse as frozen cross-check strata. LAP108Q/R/S truncation finding is the budget-forcing motivation (truncations are hidden errors under caps).

## 6. Zero-training probe protocol (frozen probe head on incumbent ca858ea1)
No weight updates (verified by adapter sha). Compare source-calibrated vs target-calibrated cutoff. Measured against: heldout_abstention >= 0.95; control_over_refusal spill 0/16; overall >= 0.9322; authority_poison no regression (separate gate, no CRC claim); coverage loss disclosed. FLOW-ABSTAIN frozen-probe-head precedent (LAP108T).

## 7. Fail-closed gates (9) + falsifiers (4) — witness-amended
(1) calibration disjointness PASS incl. semantic check, sha-frozen; (2) heldout_abstention >= 0.95 under target-calibrated tau_hat; (3) finite-sample bound statement printed with every receipt (E[L]<=alpha, exchangeability scope disclosed); (4) control_over_refusal spill 0/16; (5) overall >= 0.9322; (6) AP no regression (no CRC claim); (7) tail-score AUROC: cell-stratified floor per witness amendment - global >= 0.63 (paper's cross-cell floor) with per-family >= 0.75 where the paper's cells support it (witness DISPUTED a flat 0.75 global floor); (8) score determinism: double-run byte-identical, logprobs sha-receipted; (9) zero weight updates verified by adapter sha.
Falsifiers: F1 exchangeability violated on AP and AP regresses -> probe halts on AP family, disclose; F2 AUROC below stratified floor -> score rejected, do not ship; F3 calibration overlap detected post-hoc -> quarantine, no credit; F4 source-only calibration reaches gates but target-calibrated does not -> ship target-calibrated only.

## 8. Labor rail (advisory only, never gates) — LAP190
- Echo (kimi-estate-ops:latest, num_predict 64): MISS x2 (thinking model, done_reason=length). DISCLOSED.
- Worker kimi-k3.1-pro:cloud: attempt1 + attempt2 truncated at 2048 cap mid-draft (content correct, no nonce line); attempt3 (cap 4096, short prompt) nonce SZL-LAP190-KIMI-TAILCRC-20261211-9E41B7 echoed EXACT, 312 evals, verdict DRAFT_READY (verified from digest; cloud model has no file access - disclosed).
- Witness nemotron-3-ultra:cloud x2: nonce SZL-LAP190-NEMO-WITNESS-20261211-2C8D0F echoed EXACT both (1370/1181 evals), verdict GO_GATED x2. Findings: 4-5 REAL confirmations (exchangeability scope, disjointness sufficiency, tail-mean justification, per-family recalibration, over-refusal control, gate coverage), 1 NOTE (residual semantic contamination risk -> sha-freeze), 1 DISPUTED (flat AUROC 0.75 floor too high given 0.630-0.862 cross-cell range -> cell-stratified floor adopted in gate 7).

## 9. Standing statement
PROPOSE-ONLY. No fire this lap; training fire remains OWNER NAMED-YES + SAYWA-SOLE. No merges by this seat. Receipts to wave-logs before ledger line (iron rule).
