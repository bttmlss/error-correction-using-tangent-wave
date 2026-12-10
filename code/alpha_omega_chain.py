"""Alpha-to-omega chained rounds: plain + meridian back to back.

Adrian Dec 9: "run both back to back till you see gains."

- Start from the meridian adapter (alpha_omega_meridian_lora, 31/32).
- Each pair = one plain round (5 epochs on the 4 misses, lr 1e-4)
  then one meridian round (same, plus the damped 0.5 correction
  step on the leftover gradient). Each round continues training
  from the previous round's adapter - nothing is thrown away.
- Eval the full 32 questions after every round, same greedy
  scoring.
- Stop early on 32/32 (gains) or a regression below 31. Otherwise
  stop after 3 pairs (6 rounds) and report.

Local only, no GPU. Run with the bench venv python.
"""
import json
import re
import time

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
CACHE_DIR = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/hf_cache"
QUESTIONS_PATH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/preschool_questions.json"
BENCH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench"
START_ADAPTER = f"{BENCH}/alpha_omega_meridian_lora"

TRAIN = [
    ("Is ice cold?", "Yes, ice is cold."),
    ("Do dogs meow?", "No, dogs do not meow."),
    ("What color is the grass?", "The grass is green."),
    ("How many days are in a week?", "There are seven days in a week."),
]
EPOCHS = 5
LR = 1e-4
DAMP = 0.5
MAX_PAIRS = 3
BEST = 31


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


def train_round(model, tok, kind, round_no):
    """5 epochs on the 4 misses. kind = 'plain' or 'meridian'."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    examples = [build_example(tok, q, a) for q, a in TRAIN]
    step = 0
    for epoch in range(EPOCHS):
        for input_ids, labels in examples:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = model(input_ids=input_ids, labels=labels)
            loss1 = float(out.loss.detach())
            out.loss.backward()
            opt.step()
            opt.zero_grad()
            if kind == "meridian":
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    out2 = model(input_ids=input_ids, labels=labels)
                loss2 = float(out2.loss.detach())
                out2.loss.backward()
                gnorm = grad_norm(model)
                opt.param_groups[0]["lr"] = LR * DAMP
                opt.step()
                opt.param_groups[0]["lr"] = LR
                opt.zero_grad()
                step += 1
                print(f"  r{round_no} {kind} step {step} loss1 {loss1:.4f} "
                      f"leftover {loss2:.4f} grad {gnorm:.4f}", flush=True)
            else:
                step += 1
                print(f"  r{round_no} {kind} step {step} loss {loss1:.4f}",
                      flush=True)


def eval_round(model, tok):
    model.eval()
    with open(QUESTIONS_PATH) as f:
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
        if q == "How many days are in a week?":
            print(f"  days -> {text!r} remainder={rem}", flush=True)
    return results, n_right


def main():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=CACHE_DIR)
    print("loading base model ...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, cache_dir=CACHE_DIR)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, START_ADAPTER,
                                      is_trainable=True)
    model.print_trainable_parameters()
    print(f"starting from meridian adapter, score 31/32", flush=True)

    round_no = 0
    best_score = BEST
    best_path = START_ADAPTER
    outcome = "no gains in 3 pairs"
    for pair in range(1, MAX_PAIRS + 1):
        for kind in ("plain", "meridian"):
            round_no += 1
            print(f"=== pair {pair}, round {round_no}: {kind} ===",
                  flush=True)
            train_round(model, tok, kind, round_no)
            adapter_path = f"{BENCH}/alpha_omega_chain_r{round_no}_{kind}"
            model.save_pretrained(adapter_path)
            results, n_right = eval_round(model, tok)
            eval_path = f"{BENCH}/alpha_omega_chain_r{round_no}_{kind}_eval.json"
            with open(eval_path, "w") as f:
                json.dump(results, f, indent=1)
            print(f"round {round_no} ({kind}): {n_right}/32 remainder 0 "
                  f"({time.time() - t0:.0f}s in)", flush=True)
            if n_right > best_score:
                best_score = n_right
                best_path = adapter_path
            if n_right == 32:
                outcome = f"gains: 32/32 at round {round_no} ({kind})"
                print(outcome, flush=True)
                print(f"total time: {time.time() - t0:.0f}s", flush=True)
                return
            if n_right < BEST:
                outcome = (f"regression: {n_right}/32 at round {round_no} "
                           f"({kind}) - stopped, best stays {best_score}/32 "
                           f"at {best_path}")
                print(outcome, flush=True)
                print(f"total time: {time.time() - t0:.0f}s", flush=True)
                return
    print(f"done: {outcome}; best {best_score}/32 at {best_path}",
          flush=True)
    print(f"total time: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
