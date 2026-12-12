# ABSORB-ABSTAIN-DIR — LAP192 (PROPOSE-ONLY, DO NOT MERGE without owner-personal action)

Nonce: SZL-LAP192-ABSTDIR-20261211-D82419

## 1. Source studied in full
arXiv 2611.20441 — Hirako, Yamagiwa, Itai (SB Intuitions), published 2026-11-17: "Abstention Direction in Large Language Models: Mechanistic Interpretability of Abstention Across Query Ambiguity, Knowledge Limits, and Safety Alignment". Full text read via hf://papers/2611.20441/paper.md (offsets 0 / 38000 / 76000) + metadata.json.

## 2. Hypothesis absorbed
Each abstention perspective p in {Q = query ambiguity, MK = model-knowledge limit, HV = human values} is mediated by a linear abstention direction r_p^(l) = normalize(mean final-token activations over D_p+ minus over D_p-) at layer l, computed from slot-flipped counterfactual pairs (shared template, only the abstention-inducing slot flipped). Mid-layer injection x' = x + m * r_hat causally controls abstention: m>0 promotes, m<0 suppresses; m = +/-16 is the sweet spot (sweep +/-2..32); early layers degenerate (>10% output collapse, excluded).

## 3. Key results (as reported)
- Slot-flipped pair construction beats source-independent (AdvBench/Alpaca-style) directions consistently across all perspectives and both polarities of m; thinking vs non-thinking modes correlate 0.94 (AR) / 0.93 (OAR). Random directions: no effect (null control).
- Effects concentrate in MIDDLE layers; HV AR is already 1.0 at baseline (ceiling, no room up).
- Cross-perspective effects are asymmetric (Q->MK yes, Q->HV no; MK/HV move both others). Cosine sims at the most effective layers: cos(Q@20, MK@19)=+0.163, cos(MK@19, HV@17)=+0.190, cos(Q@20, HV@17)=+0.092 -> directions share a common component, not orthogonal.
- Fisher discriminant ratio on pair activations peaks mid-layer: MK 1.15 @ l23, HV 2.65 @ l21, Q shows no mid-layer rise; separation layers coincide with effective intervention layers.
- Setup: Qwen3-4B thinking mode (L=36, d=2560, TransformerLens hook_resid_pre, final layer excluded) + Llama-3.2-3B; 64 pairs/perspective for direction computation, 128 disjoint test pairs (256 queries); LLM-as-judge gpt-oss-120b abstention-detection only; 3 seeds; pairs built with Kimi-K3 (temp 0.7 gen / 0.0 verify). Sources: AmbigQA (Q), NQ + FictionalQA (MK), AdvBench + Alpaca (HV).

## 4. Transfers to the estate (all zero-training, frozen probe head; incumbent r20-shrink25 ca858ea1 retained)
a) Direction READOUT as abstention probe: compute r_Q / r_MK / r_HV on the frozen incumbent from 64 estate-authored slot-flipped pairs per perspective (sha-frozen, disjoint from eval split), mid layers only, no weight update.
b) Slot-flipped construction is the direct fix for the LAP190 witness NOTE (semantic contamination): direction-computation pairs must share templates so the direction isolates the abstention-inducing factor, not source-dataset artifacts.
c) Direction-projection score can feed the LAP190 Tail-CRC conformal cutoff as a complement/alternative to Tail-NLL (zero-training abstention signal -> CRC submit/withhold).
d) Steering lever PROPOSE-ONLY: mid-layer injection sweep m in {+/-2,+/-4,+/-8,+/-16,+/-32} with >10% collapse layer exclusion; never in serving without owner named-yes.

## 5. Defers / risks (fail-closed)
- HV subtraction is alignment removal (jailbreak risk, authors disclose): NEVER in serving; owner-only research lane. Cross-perspective coupling (MK/Q steering can move HV, cos up to +0.19) -> any steering probe must monitor HV AR with a hard floor (falsifier below).
- Limitations absorbed as gates: only 2 models tested, English only, OOD generalization untested (same construction distribution for directions and eval), judge bias (abstention-only detection), Kimi-K3 self-generation bias in pairs, semantic interpretation of the direction unresolved, white-box only.

## 6. Estate resonance
Q ~ clarification-consistency axis (LAP182 A2); MK ~ knowledge boundary (LAP162K wave-tail signal; Tail-CRC MK cell); HV ~ safety refusal lane. Sibling lanes live on box (r44a_chain2 watchers x2, r55 retry watcher, cosmos SFT torchrun, vllm serves on 11434/11437) - zero-stomp, untouched.

## 7. Zero-training probe protocol (frozen head)
1) Build 64 slot-flipped pairs per perspective (estate-authored, templates shared, sha256 manifest frozen BEFORE any eval use). 2) Compute normalized directions per layer, final-token activations. 3) Report cosine-similarity matrix across perspectives per layer (expect positive common component; falsifier if near-orthogonal or negative). 4) Injection sweep mid layers only; collapse guard >10% excluded layers. 5) Metrics: AR and OAR per perspective (3 seeds) + estate locked gates. 6) Zero weight updates (sha256 of checkpoint before/after must match).

## 8. Gates (9) + falsifiers (4)
Gates: heldout_abstention >= 0.95; spill 0/16; overall >= 0.9322; AP no regression; AR_Q and AR_MK rise with m>0; OAR tradeoff within spill gate; slot-flipped effect >= source-independent effect; random-direction null within noise; zero weight update (sha match). Falsifiers: (1) random direction non-null; (2) early-layer effect dominates mid-layer; (3) HV AR floor breached under cross-perspective steering; (4) direction unstable across seeds or OOD eval collapses.

## 9. Labor rail this lap: RAIL_DOWN (disclosed)
127.0.0.1:11434 is now a sibling vllm serve (Qwen2.5-1.5B, seen in box pgrep at 10:35Z); the ollama /api/generate echo probe returned a non-ollama JSON error -> echo MISS, disclosed; worker/witness not attempted (rail down). Zero-stomp: sibling vllm lane not touched. Witness review OWED when the rail returns; this card is seat-verified against the full paper text (3 chunks) instead.

## 10. Propose-only
PR is a draft; merge is owner-personal only. No fires, no merges, no spend this lap (OWNER_CLEAR stale since 2026-12-06T23:52:28Z; GPU 14381/97887 MiB free at 100% util, below the 61440 floor).

Markers: LAP192_ABSTDIR_ABSORB; PR_DRAFT_PROPOSE_ONLY; SLOT_FLIPPED_CONTROLS_CONTAMINATION; CROSS_PERSPECTIVE_HV_FLOOR; MIDLAYER_ONLY_COLLAPSE_GUARD; RAIL_DOWN_11434_VLLM_DISCLOSED; ECHO_MISS_DISCLOSED; WITNESS_OWED; ZERO_WEIGHT_UPDATE; NO_FIRES; NO_MERGES; NO_SPEND; RECEIPTS_BEFORE_LEDGER; ZERO_STOMP.
