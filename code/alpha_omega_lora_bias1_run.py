"""Alpha-to-omega LoRA with bias set to 1 (Dec 10, 2026, Adrian).

Same plain round as alpha_omega_lora_train.py - fresh LoRA on the
4 set-1 misses, 5 epochs, lr 1e-4 - but with lora_bias=True: the
LoRA B parameter gets its own trainable bias term. (PEFT's own
note: this is typically disabled; its main use is LoRA weights
extracted from a full fine-tune.)

Eval: set 1 and set 2, greedy, fixed scorer
(alpha_omega_scoring.py). References under the fixed scorer:
set 1 plain LoRA (bias off) 32/32, set 2 adapter (bias off) 31/32.

Local only, no GPU. Run with the bench venv python.
"""
import json
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from alpha_omega_scoring import score

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
CACHE_DIR = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/hf_cache"
BENCH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench"
ADAPTER_PATH = f"{BENCH}/alpha_omega_lora_bias1"

TRAIN = [
    ("Is ice cold?", "Yes, ice is cold."),
    ("Do dogs meow?", "No, dogs do not meow."),
    ("What color is the grass?", "The grass is green."),
    ("How many days are in a week?", "There are seven days in a week."),
]
EPOCHS = 5
LR = 1e-4


def build_example(tok, question, answer):
    msgs = [{"role": "user", "content": f"Question: {question}\nAnswer:"}]
    prompt = tok.apply_chat_template(msgs, tokenize=False,
                                     add_generation_prompt=True)
    completion = answer + "<|im_end|>"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(prompt + completion, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return torch.tensor([f_ids]), torch.tensor([labels])


def eval_set(model, tok, path, label):
    with open(path) as f:
        qs = json.load(f)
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
        print(f"[{label} {i + 1}/{len(qs)}] {q} -> {text!r} remainder={rem}",
              flush=True)
    print(f"{label}: {n_right}/{len(qs)} remainder 0", flush=True)
    return results


def main():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=CACHE_DIR)
    print("loading base model ...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, cache_dir=CACHE_DIR)
    base.config.use_cache = False
    cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                     target_modules=["q_proj", "v_proj"],
                     lora_bias=True,
                     task_type="CAUSAL_LM")
    model = get_peft_model(base, cfg)
    model.print_trainable_parameters()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR)

    examples = [build_example(tok, q, a) for q, a in TRAIN]
    step = 0
    for epoch in range(EPOCHS):
        for input_ids, labels in examples:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = model(input_ids=input_ids, labels=labels)
            out.loss.backward()
            opt.step()
            opt.zero_grad()
            step += 1
            print(f"step {step} (epoch {epoch + 1}) loss "
                  f"{out.loss.item():.4f}", flush=True)
    print(f"training done in {time.time() - t0:.0f}s, saving adapter ...",
          flush=True)
    model.save_pretrained(ADAPTER_PATH)

    model.eval()
    res1 = eval_set(model, tok, f"{BENCH}/preschool_questions.json",
                    "set1")
    with open(f"{BENCH}/alpha_omega_lora_bias1_eval_set1.json", "w") as f:
        json.dump(res1, f, indent=1)
    res2 = eval_set(model, tok,
                    f"{BENCH}/preschool_questions_set2.json", "set2")
    with open(f"{BENCH}/alpha_omega_lora_bias1_eval_set2.json", "w") as f:
        json.dump(res2, f, indent=1)
    print(f"total time: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
