"""Alpha-to-omega retry run (bench/alpha-to-omega.md).

Make it to where the model can reach zero error: the error sign now
flows back in as input. For each target question, the model gets up to
3 tries. After a miss, the next prompt carries the last answer and its
remainder, and the model tries again. A win (remainder 0) still gets a
zero injected in the token stream.

- Try 1: "Question: {q}\nAnswer:" (greedy, max 20 tokens).
- Try n>1: "Question: {q}\nYour last answer was: {prev}\nThat was
  wrong (remainder {rem}). Try again.\nAnswer:"
- Y / remainder scoring is the same as alpha_omega_question_run.py.

Local only, no GPU. Run with the bench venv python.
"""
import json
import re
import time

import torch

from hooked_model import HookedModel

CACHE_DIR = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/hf_cache"
QUESTIONS_PATH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/preschool_questions.json"
OUT_PATH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/alpha_omega_retry_results.json"
SEED = 20262022
MAX_TRIES = 3


def clamp_remainder(r):
    if r > 1:
        return 1
    if r < -1:
        return -1
    return r


def parse_yes_no(text):
    m = re.search(r"\b(yes|no)\b", text, re.IGNORECASE)
    if not m:
        return None
    return 1 if m.group(1).lower() == "yes" else 0


def score(text, target):
    """The remainder is the difference to the target answer (the rule
    that works): Y - t, clamped to [-1, 1]."""
    if target in ("yes", "no"):
        y = parse_yes_no(text)
        t = 1 if target == "yes" else 0
    else:
        y = 1 if target.lower() in text.lower() else 0
        t = 1
    rem = clamp_remainder(y - t) if y is not None else None
    return y, rem


def main():
    with open(QUESTIONS_PATH) as f:
        qs = json.load(f)
    hm = HookedModel(cache_dir=CACHE_DIR)
    torch.manual_seed(SEED)

    results = []
    n_reached = 0
    t0 = time.time()
    for i, item in enumerate(qs):
        q, target = item["question"], item["answer"]
        tries = []
        reached = False
        prev_text, prev_rem = None, None
        for attempt in range(1, MAX_TRIES + 1):
            if attempt == 1:
                prompt = f"Question: {q}\nAnswer:"
            else:
                prompt = (f"Question: {q}\nYour last answer was: {prev_text}\n"
                          f"That was wrong (remainder {prev_rem}). "
                          f"Try again.\nAnswer:")
            res = hm.generate(prompt, max_tokens=20, temperature=0.0)
            text = res["text"]
            y, rem = score(text, target)
            token_stream = res.get("token_log")
            zero_injected = False
            if rem == 0 and token_stream is not None:
                token_stream = list(token_stream) + [{
                    "i": len(token_stream),
                    "id": 15,  # the "0" token
                    "str": "0",
                    "prob": None,
                    "entropy": None,
                    "top5": None,
                    "injected": True,
                }]
                zero_injected = True
            tries.append({
                "attempt": attempt,
                "output": text,
                "token_stream": token_stream,
                "y": y,
                "remainder": rem,
                "zero_injected": zero_injected,
            })
            print(f"[{i + 1}/{len(qs)} try {attempt}] {q} -> {text!r} "
                  f"remainder={rem}", flush=True)
            if rem == 0:
                reached = True
                break
            prev_text, prev_rem = text, rem
        if reached:
            n_reached += 1
        results.append({
            "question": q,
            "target": target,
            "tries": tries,
            "reached_zero": reached,
            "tries_used": len(tries),
        })

    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=1, default=str)
    print(f"reached zero error on {n_reached}/{len(qs)} questions",
          flush=True)
    print(f"total time: {time.time() - t0:.0f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
