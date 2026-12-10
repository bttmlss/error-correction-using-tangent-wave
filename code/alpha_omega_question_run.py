"""Alpha-to-omega question run (bench/alpha-to-omega.md).

The full loop: input goes in, output comes out into the token stream,
remainder calculated against the system objective target (the preschool
questions in preschool_questions.json), clamped to [-1, 1].

- Input: "Question: {q}\nAnswer:" (the bench's Jeopardy format), greedy.
- Output: generated text + token stream (token_log).
- Y: yes/no -> 1 for yes, 0 for no (first yes/no word in the output);
  open -> 1 if the target answer appears in the output, else 0.
- Target t: yes/no -> 1 for yes, 0 for no; open -> 1.
- Remainder = clamp(Y - t, -1, 1). None if the output can't be parsed.

Local only, no GPU. Run with the bench venv python.
"""
import json
import re
import time

import torch

from hooked_model import HookedModel

CACHE_DIR = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/hf_cache"
QUESTIONS_PATH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/preschool_questions.json"
OUT_PATH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/alpha_omega_question_results.json"
SEED = 20262022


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


def main():
    with open(QUESTIONS_PATH) as f:
        qs = json.load(f)
    print(f"{len(qs)} target questions", flush=True)
    hm = HookedModel(cache_dir=CACHE_DIR)
    torch.manual_seed(SEED)

    results = []
    n_scored = 0
    n_right = 0
    t0 = time.time()
    for i, item in enumerate(qs):
        q, target = item["question"], item["answer"]
        res = hm.generate(f"Question: {q}\nAnswer:",
                          max_tokens=20, temperature=0.0)
        text = res["text"]
        if target in ("yes", "no"):
            y = parse_yes_no(text)
            t = 1 if target == "yes" else 0
        else:
            y = 1 if target.lower() in text.lower() else 0
            t = 1
        rem = clamp_remainder(y - t) if y is not None else None
        if rem is not None:
            n_scored += 1
            if rem == 0:
                n_right += 1
        token_stream = res.get("token_log")
        zero_injected = False
        if rem == 0 and token_stream is not None:
            # They won: inject a zero in the token stream.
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
        results.append({
            "question": q,
            "target": target,
            "output": text,
            "token_stream": token_stream,
            "n_sampled": res.get("n_sampled"),
            "y": y,
            "remainder": rem,
            "zero_injected": zero_injected,
        })
        print(f"[{i + 1}/{len(qs)}] {q} -> {text!r} "
              f"Y={y} target={target} remainder={rem}", flush=True)

    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=1, default=str)
    print(f"remainder 0 on {n_right}/{n_scored} scored "
          f"({len(qs) - n_scored} unparsed)", flush=True)
    print(f"total time: {time.time() - t0:.0f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
