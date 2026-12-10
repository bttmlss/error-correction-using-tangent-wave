# Set 4 — the harder set (built Dec 10, 2026, morning)

Up the ante, for real this time: instead of guessing which questions are
hard, the base model was probed first and set 4 was built from what it
actually missed.

## How it was built

- 89 candidate questions written (two-digit multiplication, division,
  percentages, squares/cubes, fractions, word problems, harder facts,
  prime traps) — `harder_candidates.json` (48) + `harder_candidates2.json` (41).
- Base Qwen2.5-1.5B-Instruct probed on all 89, same prompt and scorer as
  sets 1–3 (greedy, 20 tokens). Logs: `harder_probe.log`,
  `harder_probe2.log`. Results: `harder_candidates_base_eval.json`,
  `harder_candidates2_base_eval.json`.
- Round 1: base 41/48. Round 2: base 24/41.
- Set 4 = the 23 real misses + 9 it got right (to check nothing breaks).
  Saved as `harder_questions_set4.json`. **Base score on set 4: 9/32.**

## What the misses look like

- 17 of the 23 are the model explaining instead of answering — it starts
  "To find the result..." and the 20-token cap cuts it off before the
  number lands. Same pattern as set 1's grass answer.
- 6 are genuinely wrong: 97 is not prime (it is), double 16 refused,
  octopus has eight hearts (three), most moons is Jupiter (Saturn),
  2 is not the only even prime (it is), plus the gravity wording miss.

## Scorer fix (same morning)

- "The capital of Brazil is Brasília" was scored a miss because í ≠ i.
  `alpha_omega_scoring.py` now strips accents on both sides before the
  substring match. All 17 self-tests pass, including the two new accent
  cases. Re-scoring moved round 2 from 24/41 to 25/41.

## Ready to run

- `alpha_omega_set4_eval.py` — base vs the chained 32/32 adapter on set 4,
  same as the set 2/3 evals. Needs Adrian's go to run.
- Next step after that: train on the 23 misses the same way set 1 was
  trained on its 4, then re-run all 32.
