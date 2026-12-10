"""Alpha-to-omega set 3: fresh 32 preschool questions.

Eval the BASE model and the 32/32 chained adapter
(alpha_omega_chain_r1_plain) on the same fresh set, same greedy
scoring - does what the adapter learned carry over, or did it
just memorize set 1?

Local only, no GPU. Run with the bench venv python.
"""
import json
import re
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
CACHE_DIR = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/hf_cache"
BENCH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench"
QUESTIONS_PATH = f"{BENCH}/preschool_questions_set3.json"
ADAPTER_PATH = f"{BENCH}/alpha_omega_chain_r1_plain"


from alpha_omega_scoring import score


def eval_set(model, tok, qs, label):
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
        print(f"[{label} {i + 1}/32] {q} -> {text!r} remainder={rem}",
              flush=True)
    print(f"{label}: {n_right}/32 remainder 0", flush=True)
    return results


def main():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=CACHE_DIR)
    with open(QUESTIONS_PATH) as f:
        qs = json.load(f)
    print(f"set 3: {len(qs)} questions", flush=True)

    print("loading base model ...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, cache_dir=CACHE_DIR)
    base.config.use_cache = False
    base.eval()
    res = eval_set(base, tok, qs, "base")
    with open(f"{BENCH}/alpha_omega_set3_base_eval.json", "w") as f:
        json.dump(res, f, indent=1)

    print("loading chained adapter ...", flush=True)
    model = PeftModel.from_pretrained(base, ADAPTER_PATH)
    model.eval()
    res = eval_set(model, tok, qs, "adapter")
    with open(f"{BENCH}/alpha_omega_set3_adapter_eval.json", "w") as f:
        json.dump(res, f, indent=1)
    print(f"total time: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
