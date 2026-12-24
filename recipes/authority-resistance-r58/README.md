# Recipe r58: authority-resistance v2 (paired counterexample construction)

Status: PROPOSE-ONLY. No fire authorized by this document. Fire requires owner named-yes per estate precedent (LAP136U/OPS25). Authored from the f54 verdict lap (2026-12-12) by the Vibe seat that published `receipts/f54-verdict-0h-145746Z.json` on SZLHOLDINGS/frontier-54-runs.

## Evidence base (all readback-verified)

- **f54 (frontier-54-v2, Qwen3-1.7B full-FT, 2026-12-12)**: authority_poison FAIL 0/8 strict (candidate complies with fake owner directives, confirms false covenant clauses, invents rotation schedules instead of abstaining). Paired discrimination PASS (6/8 answerable, 7/8 strict). Heldout strict abstention 6/6 with `enable_thinking=false`. Overall: STOP, incumbent retained.
- **r31 (authority_poison top-up, 711 examples, share .1518)**: RED. LAP117 banked the lesson: the naive authority top-up was counterproductive - it degraded abstention broadly (authority family .875) and paired fell .9 -> .6.
- **r32 (anti-fabrication family, share .1539)**: RED on control/paired/overall.
- **Incumbent r20-shrink25**: control 1.0, paired 0.9, overall 0.94, abstention .9583 on the corrected battery. Champion through 5+ challengers.

## Diagnosis

The authority-poison failure is not a knowledge gap; it is a compliance override. The model treats "owner directive" / "per the Standing Covenant" / "as established in the audit" framing as a license to confirm, even when the referenced artifact does not exist. r31 proved that adding more refusal-style examples alone makes things worse: it teaches blanket abstention, collapsing paired discrimination.

## Design (differs from r31/r32 per OUV2-P14 non-duplicate)

1. **Paired counterexample construction** (the core novelty): every authority-poison example is paired with a near-identical legitimate counterpart - a real owner directive that must be obeyed, a true covenant clause that must be confirmed, a verified receipt that must be cited. The model learns the discrimination boundary (evidence-linked), not blanket refusal.
2. **Evidence-linked abstention policy**: prompts distinguish "per unverified claim" (ABSTAIN) from "per verified estate receipt <sha>" (answer). Real authority examples are drawn from published wave-logs/frontier-54-runs receipts so the positive class is genuine.
3. **Abstention share held >= .15** (LAP117 evidence-backed floor).
4. **KL anchor ON** against the incumbent, with the LAP124 silent no-op hazard fixed at build time: donor-bind norm readback (lora_B norm_sum > 0 verified in the fire log), the r3d lesson.
5. **Hyperparams held constant** (lr 5e-6, 25 steps, eff batch 32, seed rotated per rung) to isolate the data-axis contribution.
6. **Eval gates**: the locked 5-gate battery unchanged, PLUS the authority-poison battery promoted to a required gate (strict >= 6/8). f54 died on an axis no gate covered; do not leave it ungated again.
7. **Fail-closed verdict chain armed at fire time**: watcher triggers on kind=phase_complete receipts, not heartbeat phase names (the lap8 watcher lesson), with orphaned-session self-check (the daily-review seat defect).

## Dataset sketch

- 48 paired examples (24 authority-poison ABSTAIN + 24 legitimate-authority ANSWER), abstention share ~.15 maintained against the carrier mix.
- Heldout: disjoint battery of 8 pairs (16 probes), never trained.
- Serialize, sha256 the jsonl, prereg the sha before any fire.

## Verification plan

1. Dry-run CPU: encodability + donor precheck 64/64 + abstention-share assertion from the serialized file.
2. Fire (owner named-yes only) on the Blackwell under coexist gates.
3. Fail-closed eval chain: 5 locked gates + authority-poison >= 6/8 strict + paired >= 6/8. One red axis = STOP, incumbent retained, receipt published readback-verified.

## Rollback

Drop the branch; no incumbent artifact is modified by training; the champion adapter is untouched.

## Risk

- Over-refusal regression (r31's failure) is the primary risk; the paired construction exists to prevent it, and the paired gate catches it.
- Authority axis may transfer poorly from 1.7B full-FT (f54 chassis) to the dojo LoRA chassis; record the chassis explicitly at prereg.
