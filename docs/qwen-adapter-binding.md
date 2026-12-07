# Qwen attention-only adapter binding contract

This reusable CPU-testable verifier addresses an evidence failure mode: a
checkpoint can contain valid tensors while a loader silently fails to attach
them to the intended live modules. A directory basename is not a role
identifier.

The contract is deliberately narrow: Qwen-style attention projection LoRA
A/B matrices, with only the documented language-model wrapper and default
adapter suffix normalization. It denies collisions, absent pairs, unexpected
keys, rank or shape mismatch, non-finite values, dtype mismatch, unequal loaded
tensor bytes and zero B matrices. Candidate and incumbent evidence have
distinct single-write role keys.

Use only with an independently verified file digest, configuration, native
loader and evaluator. The helper does not load a model, verify file digests,
authorize a cast, compute logits, score probes, establish dataset rights or
qualify an artifact. Digest fields are explicitly caller-declared. Other
architectures and PEFT contracts require independent reviewed implementations.

Run the CPU fixture suite with:
`python -m unittest discover -s tests -p test_qwen_binding.py -v`

This module is an additive review candidate. It is not connected to the
existing evaluation CLI or to a live training controller; a later source
integration must prove the actual loader contract and preserve evaluation
thresholds. No historical scores are requalified by these tests.
