"""Alpha-to-omega meridian backprop run (bench/alpha-to-omega.md).

Meridian backprop = correct the backprop itself (the
Meridian-Back-Propagation repo): after pass 1, run forward again and
backprop again WITHOUT stepping yet. That leftover gradient IS the
error signal of pass 1 - if pass 1 had been perfect it would be
zero. Damp it by 0.5 and apply it as a second step, on the same
example.

- Fresh LoRA (same config as the plain backprop round) on the 4
  misses, 5 epochs. Per example per epoch: pass 1 full AdamW step
  (lr 1e-4), then the leftover-gradient correction step at lr x 0.5.
- Eval: same 32 questions, greedy, same scoring. Reference is the
  plain LoRA round: 31/32 remainder 0.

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
BEFORE_PATH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/alpha_omega_lora_eval.json"
ADAPTER_PATH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/alpha_omega_meridian_lora"
OUT_PATH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/alpha_omega_meridian_eval.json"

TRAIN = [
    ("Is ice cold?", "Yes, ice is cold."),
    ("Do dogs meow?", "No, dogs do not meow."),
    ("What color is the grass?", "The grass is green."),
    ("How many days are in a week?", "There are seven days in a week."),
]
EPOCHS = 5
LR = 1e-4
DAMP = 0.5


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


def grad_norm(model):
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += float(p.grad.float().norm()) ** 2
    return total ** 0.5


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
            # Pass 1: full step.
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = model(input_ids=input_ids, labels=labels)
            loss1 = float(out.loss.detach())
            out.loss.backward()
            opt.step()
            opt.zero_grad()
            # Error signal: forward + backprop again, no step yet.
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out2 = model(input_ids=input_ids, labels=labels)
            loss2 = float(out2.loss.detach())
            out2.loss.backward()
            gnorm = grad_norm(model)
            # Meridian correction: damped step on the leftover gradient.
            opt.param_groups[0]["lr"] = LR * DAMP
            opt.step()
            opt.param_groups[0]["lr"] = LR
            opt.zero_grad()
            step += 1
            print(f"step {step} (epoch {epoch + 1}) loss1 {loss1:.4f} "
                  f"leftover loss {loss2:.4f} leftover grad norm "
                  f"{gnorm:.4f}", flush=True)
    print(f"training done in {time.time() - t0:.0f}s, saving adapter ...",
          flush=True)
    model.save_pretrained(ADAPTER_PATH)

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
    print(f"plain LoRA before: {before_right}/{len(before)} remainder 0; "
          f"after meridian: {n_right}/{n_scored} remainder 0", flush=True)
    print(f"total time: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
