# Alpha-to-omega results ledger

Dec 9–10, 2026. Model: Qwen2.5-1.5B-Instruct, local CPU, seed 20262022.
Every eval is greedy, 20 tokens, prompt `"Question: {q}\nAnswer:"`.
Scores are remainder-0 counts out of 32 unless noted. The fixed
scorer (Dec 9) counts a digit and its word as the same answer
("7" = "seven") and strips accents ("Brasília" = "brasilia").

## The loop

- **Word bank:** 501/501 random words from the model's own vocabulary,
  each hashed (SHA-256 byte-mean) to a single float. A win injects a
  zero token (id 15) into the stream.
- **Remainder:** clamp(answer − target, −1, 1). 0 is the win.
- **Set 1 — 32 preschool questions** (`code/questions/preschool_questions.json`):
  base 28/32 (29/32 fixed scorer). 4 misses: ice not cold, dogs meow
  (genuine wrong answers), grass color cut off at 20 tokens, days
  ("7" vs "seven", scorer miss).
- **Retry loop** (up to 3 tries, remainder fed back): rescued none
  of the 4 — greedy repeats the same answer.
- **Float-drift variant** (remainder = last-token float − seed-token
  float): 0/32 hit zero exactly. Rejected; the working rule is
  remainder against the target answer.

## Backprop rounds (set 1, fresh LoRA each time unless noted)

- **Plain LoRA** on the 4 misses (r=8, lr 1e-4, 5 epochs): 31/32
  (32/32 fixed scorer). Fixed ice, dogs, grass. Days still "7".
- **Residual-as-target:** train on the residual array instead of the
  answers. 28/32 — the model learned "always 0", the base rate.
  It learned none of the error signal.
- **Meridian backprop:** correct the backprop itself — after a pass,
  forward + backprop again without stepping; the leftover gradient is
  the error of that pass; take a damped half step on it. 31/32
  (32/32 fixed scorer). The correction changed nothing in the score.
- **Chained rounds** (plain + meridian back to back, each round
  continuing from the last adapter): gains on round 1 — one plain
  round on top of the meridian adapter, 32/32, days flipped to
  "seven". Best adapter: `alpha_omega_chain_r1_plain` (not in this
  repo — see below).
- **Bias set to 1** (`lora_bias=True`, Dec 10): plain round 32/32
  set 1, 30/32 set 2. No help — soup flipped to "I use chopsticks".

## Fresh sets (generalization)

- **Set 2 — 32 fresh preschool questions:** base 27/32 (28/32 fixed),
  chained adapter 30/32 (31/32 fixed). Carried +3, not memorization.
  Both still miss the fingers question (model refuses it) and months
  ("12" vs "twelve", fixed by the scorer).
- **Set 3 — 32 grade-school questions:** base 31/32 (32/32 fixed),
  adapter 31/32 (32/32 fixed). The harder set was not harder — the
  base already knew it all. The one miss was the digit artifact
  flipped ("three" vs "3").
- **Set 4 — 32 harder questions, built Dec 10 by probing:** the base
  was probed on 89 harder candidates (two-digit math, percentages,
  primes, word problems); set 4 is its 23 real misses + 9 it got
  right. **Base starts at 9/32.** 17 misses are the model explaining
  instead of answering before the 20-token cap; 6 are genuinely wrong
  (97 not prime, octopus has eight hearts, most moons is Jupiter).
  Adapter eval pending.

## Real benchmark

- **MMLU subset** (171 questions, 3 per subject across all 57):
  base 111/171 = 64.9%, chained adapter 113/171 = 66.1%. Net +2 —
  pure churn (fixed 4, broke 2, no subject pattern). The preschool
  training neither helped nor hurt real benchmark knowledge.

## Bottom line

Plain backprop did the work. The fancy corrections did not beat it.
The training carried over to fresh questions (+3 on set 2) and left
MMLU alone. The remaining misses are mostly the model explaining
past the token cap, not wrong answers.
