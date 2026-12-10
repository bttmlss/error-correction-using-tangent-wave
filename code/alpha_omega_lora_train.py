"""Alpha-to-omega weight backprop (bench/alpha-to-omega.md).

Train the model on the questions: LoRA fine-tune of Qwen2.5-1.5B-Instruct
on the 4 questions it missed (the nonzero remainders — the error signal),
then re-run all 32 target questions and compare against the pre-training
score (28/32 remainder 0).

- Training pairs: question -> correct short answer, in the same
  "Question: {q}\nAnswer:" chat format as the eval. Loss only on the
  completion tokens.
- LoRA r=8, alpha=16, q_proj+v_proj, lr 1e-4, 5 epochs over the 4
  examples (one example per step, 20 steps total), CPU, bf16 base.
- Eval: greedy, 20 tokens, same scoring as alpha_omega_question_run.py.

Local only, no GPU. Run with the bench venv python.
"""
import json
import re
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
CACHE_DIR = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/hf_cache"
QUESTIONS_PATH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/preschool_questions.json"
BEFORE_PATH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/alpha_omega_question_results_pre_inject.json"
ADAPTER_PATH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/alpha_omega_lora"
OUT_PATH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/alpha_omega_lora_eval.json"

# The 4 misses (nonzero remainder) with their correct answers.
TRAIN = [
    ("Is ice cold?", "Yes, ice is cold."),
    ("Do dogs meow?", "No, dogs do not meow."),
    ("What color is the grass?", "The grass is green."),
    ("How many days are in a week?", "There are seven days in a week."),
]
EPOCHS = 5
LR = 1e-4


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
    if target in ("yes", "no"):
        y = parse_yes_no(text)
        t = 1 if target == "yes" else 0
    else:
        y = 1 if target.lower() in text.lower() else 0
        t = 1
    return clamp_remainder(y - t) if y is not None else None


def build_example(tok, question, answer):
    msgs = [{"role": "user", "content": f"Question: {question}\nAnswer:"}]
    prompt = tok.apply_chat_template(msgs, tokenize=False,
                                     add_generation_prompt=True)
    completion = answer + "<|im_end|>"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(prompt + completion, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return torch.tensor([f_ids]), torch.tensor([labels])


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
            # Batch the 4 examples one at a time (short, equal-ish length);
            # simple per-example steps keep padding out of the picture.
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

    # Eval with the adapter on all 32 questions.
    model.eval()
    with open(QUESTIONS_PATH) as f:
        qs = json.load(f)
    results = []
    n_right = 0
    n_scored = 0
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
        if rem is not None:
            n_scored += 1
            if rem == 0:
                n_right += 1
        results.append({"question": q, "target": target,
                        "output": text, "remainder": rem})
        print(f"[{i + 1}/{len(qs)}] {q} -> {text!r} remainder={rem}",
              flush=True)
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=1)
    before = json.load(open(BEFORE_PATH))
    before_right = sum(1 for e in before if e["remainder"] == 0)
    print(f"before: {before_right}/{len(before)} remainder 0; "
          f"after LoRA: {n_right}/{n_scored} remainder 0", flush=True)
    print(f"total time: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
