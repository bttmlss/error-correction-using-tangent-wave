# Unclamped remainder — results (Dec 10, 2026, branch unclamped-remainder)

Qwen2.5-1.5B-Instruct, CPU fp32 generation, greedy 20 tokens, chat template,
"Question: {q}\nAnswer:", seed 20262022, set 1 (32 preschool questions).
Only change: the remainder clamp in alpha_omega_scoring.py can be turned off.

## Key fact
Under the working rule the remainder is Y - t with Y, t in {0, 1}, so it is
already -1, 0 or 1. The clamp fired 0 times in every saved ledger eval and in
every run here. Removing it changes nothing on that rule.
The only rule where the clamp fires is the rejected float-drift rule
(last-token hash float - first-token hash float): 31/32 firings in the base run.

## Scores (orig scorer / fixed scorer)
| arm | clamped | unclamped |
|---|---|---|
| A base loop (reproduction) | 28 / 29 | 28 / 29 |
| B retry, label remainder fed back | 29 (fixed) | 29 (fixed) |
| C plain LoRA on 4 misses, loss x abs(label rem) | 31 / 32 | 31 / 32 |
| D LoRA, loss x abs(float-drift rem) | 31 / 32 | 30 / 31 |
| E retry, float-drift remainder fed back | 29 (fixed) | 29 (fixed) |

D unclamped: weights 5.34 / 41.41 / 0.906 / 9.16 (ice / dogs / grass / days)
vs about 1 clamped. The grass question went back to wrong ("The color of the
grass can vary..."). Single seed. C clamped vs C unclamped had identical inputs
yet differed in wording on one question ("Is the sun cold?"), which is CPU
bf16 run-to-run noise.
Base token stream: 436 tokens over 32 questions (same count as the ledger run).
