# Error Correction using Tangent Wave

Adrian's error-correction work, built with Muse (Agent A). The live
direction is the **alpha-to-omega loop** — see `alpha-to-omega.md` for
the design in Adrian's own words, and `alpha-to-omega-results.md`
for the full results ledger.

## What is here

- `alpha-to-omega.md` — the design draft, dictated by Adrian Dec 9, 2026.
- `alpha-to-omega-results.md` — the results ledger: every run, both scores.
- `code/` — the bench scripts (Qwen2.5-1.5B-Instruct, local CPU).
- `code/questions/` — the question sets (preschool, grade-school, harder set 4, MMLU subset).
- `code/results/` — the eval outputs behind the ledger.

## Run it

```bash
pip install -r requirements.txt
cd code
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python alpha_omega_set2_eval.py
```

The model needs to be cached locally first (Qwen/Qwen2.5-1.5B-Instruct).
Adapters are not in this repo — they are small LoRA weights saved
alongside the bench, named in the ledger where they matter.

## The one-line story

Dec 9–10, 2026: the loop went from 28/32 to 32/32 on its own
questions, carried +3 to a fresh set, and left MMLU alone (64.9% base
vs 66.1% adapter). The plain backprop did the work; the fancy
corrections (residual-as-target, meridian) did not beat it.
