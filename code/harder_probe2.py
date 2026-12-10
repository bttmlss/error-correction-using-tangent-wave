"""Probe the BASE model on harder candidate questions.

Same prompt and scorer as the set 2/3 evals (alpha_omega_set2_eval.py
+ alpha_omega_scoring.py), base model only. Purpose: find which
candidates the base actually gets wrong, so set 4 is built from
real misses instead of guessed-hard questions.

Local only, no GPU. Run with the bench venv python.
"""
import json
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/home/hatch/workspace/ai-theory/tangent_experiment/bench")

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
CACHE_DIR = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/hf_cache"
BENCH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench"

from alpha_omega_scoring import score


def main():
    t0 = time.time()
    with open(f"{BENCH}/harder_candidates2.json") as f:
        qs = json.load(f)
    print(f"candidates: {len(qs)}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=CACHE_DIR)
    print("loading base model ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, cache_dir=CACHE_DIR)
    model.config.use_cache = False
    model.eval()
    results = []
    n_right = 0
    for i, item in enumerate(qs):
        q, target = item["question"], item["answer"]
        msgs = [{"role": "user", "content": f"Question: {q}\nAnswer:"}]
        prompt = tok.apply_chat_template(msgs, tokenize=False,
                                         add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt")["input_ids"]
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            gen = model.generate(ids, max_new_tokens=20, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(gen[0][ids.shape[1]:], skip_special_tokens=True)
        rem = score(text, target)
        if rem == 0:
            n_right += 1
        results.append({"question": q, "target": target,
                        "output": text, "remainder": rem})
        print(f"[base {i + 1}/{len(qs)}] {q} -> {text!r} remainder={rem}",
              flush=True)
    print(f"base: {n_right}/{len(qs)} remainder 0", flush=True)
    with open(f"{BENCH}/harder_candidates2_base_eval.json", "w") as f:
        json.dump(results, f, indent=1)
    print(f"total time: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
