"""MMLU eval (bench/mmlu_subset.json): base vs the 32/32 chained
adapter, 0-shot, one forward per question.

The prompt is the same Question:/Answer: shape as the alpha-to-omega
loop, with the four choices listed. The model's pick is the
highest-logprob next token among A/B/C/D (best of the bare and
space-prefixed token forms). Accuracy is the metric - no remainder
here, this is the benchmark's own score.

Local only, no GPU. Run with the bench venv python.
"""
import json
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
CACHE_DIR = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/hf_cache"
BENCH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench"
SUBSET_PATH = f"{BENCH}/mmlu_subset.json"
ADAPTER_PATH = f"{BENCH}/alpha_omega_chain_r1_plain"

LETTERS = ["A", "B", "C", "D"]


def build_prompt(tok, item):
    choices = "\n".join(
        f"{LETTERS[i]}. {c}" for i, c in enumerate(item["choices"]))
    content = (f"Question: {item['question']}\n{choices}\nAnswer:")
    msgs = [{"role": "user", "content": content}]
    return tok.apply_chat_template(msgs, tokenize=False,
                                   add_generation_prompt=True)


def pick(model, tok, prompt, letter_ids):
    ids = tok(prompt, return_tensors="pt")["input_ids"]
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(input_ids=ids)
    logits = out.logits[0, -1].float()
    logp = torch.log_softmax(logits, dim=-1)
    best = []
    for letter in LETTERS:
        forms = letter_ids[letter]
        best.append(max(float(logp[i]) for i in forms))
    return int(torch.argmax(torch.tensor(best)))


def eval_model(model, tok, items, letter_ids, label):
    results = []
    n_right = 0
    for i, item in enumerate(items):
        prompt = build_prompt(tok, item)
        choice = pick(model, tok, prompt, letter_ids)
        ok = choice == item["answer"]
        n_right += int(ok)
        results.append({"subject": item["subject"],
                        "question": item["question"],
                        "choices": item["choices"],
                        "answer": item["answer"], "pick": choice,
                        "correct": ok})
        if (i + 1) % 20 == 0 or i + 1 == len(items):
            print(f"[{label}] {i + 1}/{len(items)} "
                  f"acc so far {n_right}/{i + 1}", flush=True)
    print(f"{label}: {n_right}/{len(items)} = "
          f"{100.0 * n_right / len(items):.1f}%", flush=True)
    return results, n_right


def main():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=CACHE_DIR)
    with open(SUBSET_PATH) as f:
        items = json.load(f)
    print(f"MMLU subset: {len(items)} questions", flush=True)
    letter_ids = {}
    for letter in LETTERS:
        ids = set()
        for form in (letter, " " + letter):
            ids.update(tok(form, add_special_tokens=False)["input_ids"])
        letter_ids[letter] = sorted(ids)
    print(f"letter token ids: {letter_ids}", flush=True)

    print("loading base model ...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, cache_dir=CACHE_DIR)
    base.config.use_cache = False
    base.eval()
    res, _ = eval_model(base, tok, items, letter_ids, "base")
    with open(f"{BENCH}/mmlu_eval_base.json", "w") as f:
        json.dump(res, f, indent=1)

    print("loading chained adapter ...", flush=True)
    model = PeftModel.from_pretrained(base, ADAPTER_PATH)
    model.eval()
    res, _ = eval_model(model, tok, items, letter_ids, "adapter")
    with open(f"{BENCH}/mmlu_eval_adapter.json", "w") as f:
        json.dump(res, f, indent=1)
    print(f"total time: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
