# Weight Surgeon — unit-level weight-space programming for Synalinks

SynaLinks "Weight Space Programming" hackathon entry (work in progress).
Pure Python standard library prototype: no gradients, no training loop,
no third-party dependencies.

## Idea / innovation

Issue #390 proposes a `NeuralNetwork` module whose trainable variable is the
network itself as JSON (architecture + weights keyed by path), rewritten by an
RLM agent in a sandbox under an evaluation budget. This project implements
that contract dependency-free and adds three findings/mechanisms:

1. **Unit-level semantic edits beat scalar edits.** A dead hidden unit cannot
   be revived by single-weight coordinate search: incoming and outgoing
   weights are multiplicatively coupled, so either edit alone changes the
   loss by exactly zero. Proposing whole-unit templates (OR / AND / NAND /
   projections — the kind of thing an LLM writes from a plain-language goal)
   repairs it in a handful of evaluations. Measured below: 54 evaluations
   vs 300 for blind mutation, with better held-out accuracy. This now
   generalises beyond binary inputs: on a 6-feature tabular task (two moons
   + 4 noise features) starting from an all-zero, fully dead network, unit
   templates generated from training-batch statistics (class-mean/LDA
   direction, feature projections and pairs, projection-quantile
   thresholds, ranked per unit by residual correlation) reach 0.9975
   held-out accuracy in 1093 evaluations, vs 0.8575 for blind mutation at
   the same 1200 budget. Proposal statistics are computed on the training
   batch and disclosed as such; the budget counts candidate networks
   actually evaluated.
2. **Permutation-aligned weight arithmetic.** Naive averaging of two
   independently repaired networks destroys them (hidden-unit permutation
   symmetry); aligning units before the alpha-merge preserves accuracy.
   Alignment is a Hungarian assignment (O(h³) per hidden layer, stdlib
   implementation, verified against brute force for h ≤ 7) instead of
   h! permutation search, and works layer by layer for deeper nets.
   Measured below at hidden width 16, where brute force is infeasible.
3. **Function-preserving growth.** Widening any hidden layer starts the new
   unit silent (outgoing weights 0), so behaviour is bit-identical before
   tuning — Net2Net-style growth the optimizer can trust.

Host-side guarantees mirrored from issue #390: candidates are validated
(path/shape/`max_params`) before acceptance, invalid candidates cost no
evaluation, the evaluation budget is enforced by the host, and the search
only ever sees the training batch (validation decides survival).

## Layout

- `weightspace.py` — JSON network variable, validator, forward pass,
  budgeted sparse repair (logic-gate templates for binary inputs,
  data-statistics templates for continuous multi-feature inputs, then
  pattern search), random-mutation baseline, function-preserving growth
  of any hidden layer, Hungarian-aligned/naive merging, zero-evaluation
  analytic weight writing, deterministic moons-tabular dataset.
- `experiment.py` — reproducible experiment; writes `results/results.json`.
- `tests/test_weightspace.py` — 13 tests (validation, JSON round-trip,
  budget enforcement, growth invariance, aligned merge, Hungarian vs
  brute force + rectangular/large, template generation, tabular repair
  from a dead net, multi-layer growth/merge).

Run: `python3 experiment.py`

## Measured results (2026-12-17, deterministic, stdlib only)

| Setting | Evaluations | Train acc | Held-out val acc |
|---|---|---|---|
| Broken XOR (dead unit), before | — | 0.75 | 0.75 |
| Zero-evaluation analytic write | 0 | 1.00 | 0.875 |
| **Unit-level sparse repair (budget 300)** | **54 used** | **1.00** | **0.9375** |
| Random mutation baseline (budget 300) | 300 used | 1.00 | 0.8125 |
| Naive merge of two repaired nets | — | — | 0.5625 |
| Permutation-aligned merge | — | — | 0.9375 |
| Function-preserving growth | — | max output diff 0.0 | — |
| Moons-tabular [6,8,1] all-zero net, before | — | 0.50 | 0.50 |
| **Unit-template repair (budget 1200)** | **1093 used** | **1.00** | **0.9975** |
| Random mutation baseline (budget 1200) | 1200 used | 0.875 | 0.8575 |
| Naive merge at hidden width 16 (permuted twin) | — | — | 0.90 |
| Hungarian-aligned merge, width 16 | — | max output diff 0.0 | 0.9975 |

Moons-tabular setting: 200 train / 400 held-out, features 0–1 are two
moons (noise σ=0.08), features 2–5 are standard-normal distractors;
deterministic seeds. The width-16 merge grows the repaired tabular net
8→16 with silent units, then merges it with a permuted copy of itself.
All numbers above re-measured 2026-12-17 after the generalisation; the
original XOR numbers are unchanged.

## Milestones to submission (2027-01-15 23:59 Europe/Paris)

1. ✅ Local prototype + experiment + tests (this skeleton).
2. ✅ Generalise beyond 2-input/1-hidden-layer: multi-feature tabular task
   (moons + noise features), unit templates from data statistics,
   larger nets (Hungarian alignment instead of brute-force permutations,
   layer-wise for deeper nets; growth of any hidden layer).
   Remaining limit: the template-proposal phase covers one hidden layer;
   deeper nets currently get pattern search + aligned merging/growth.
3. Synalinks integration layer: wrap as `NeuralNetwork`-style module +
   JSON trainable variable; optional Keras/NumPy-backend converter
   (`from_keras`/`to_keras`) — only after reviewing upstream code.
4. LLM-in-the-loop mode: agent proposes unit templates / weight edits,
   host enforces budget + validation; report LM token consumption.
5. Benchmark suite (broken-unit repair, XOR/parity, moons, tabular),
   compare budgeted vs zero-evaluation vs random/OMEGA-style mutation.
6. Public GitHub repo under Apache-2.0 + submission form before deadline.

## Disclosure

Built by the participant with AI-agent assistance (code drafting and
experiment design); all results above were produced by running the code in
this repository. No prior public code was reused beyond the public hackathon
subject/issue #390 design directions. Final submission will carry an
Apache-2.0 LICENSE as required by the rules (Art. 8.2).
