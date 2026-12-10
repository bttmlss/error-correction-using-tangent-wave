"""Unclamped-remainder variant of the alpha-to-omega loop (Dec 10, 2026).

Branch unclamped-remainder. Adrian: remove the clamp that restricts the
remainder to -1/0/1, let the raw remainder pass through, keep everything
else the same (zero injected AFTER generation on a win, supervised
correct/incorrect tagging, plain LoRA backprop on the misses).

Arms (same model, seed, prompt, greedy 20 tokens as the ledger):
  A  base loop, 32 set-1 questions, scored clamped vs unclamped,
     original + fixed scorer; zero token (id 15) injected after a win.
  B  retry loop (remainder fed back into the prompt), clamped vs unclamped.
  C  plain LoRA on the remainder!=0 questions (r=8, a=16, q/v, lr 1e-4,
     5 epochs), loss scaled by |remainder| -> clamped vs unclamped.
  Extra (float-drift rule, the only rule where |r| can exceed 1):
  D  LoRA on the same misses, loss scaled by |float-drift remainder|,
     clamped vs raw.  E  retry loop with float-drift remainder in the
     prompt, clamped vs raw.
"""
import hashlib
import json
import os
import re
import sys
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

import alpha_omega_scoring as S

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
CACHE_DIR = os.path.join(HERE, "..", "hf_cache")
QUESTIONS = os.path.join(HERE, "questions", "preschool_questions.json")
OUT_DIR = os.path.join(HERE, "..", "runs")
SEED = 20262022
ZERO_ID = 15
ARMS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["A", "B", "C", "D", "E"]
# Optional: which clamp modes to run for arms B-E ("both", "unclamped", "clamped"),
# and a saved results file to reuse arm A from (skips regenerating it).
MODES = {"both": (True, False), "unclamped": (False,), "clamped": (True,)}[
    os.environ.get("UNCLAMP_MODES", "both")]
REUSE_A = os.environ.get("UNCLAMP_REUSE_A")
OUT_NAME = os.environ.get("UNCLAMP_OUT", "unclamp_results.json")
torch.set_num_threads(int(os.environ.get("UNCLAMP_THREADS", torch.get_num_threads())))
TRAIN_ANSWERS = {  # same supervised answers as alpha_omega_lora_train.py
    "Is ice cold?": "Yes, ice is cold.",
    "Do dogs meow?": "No, dogs do not meow.",
    "What color is the grass?": "The grass is green.",
    "How many days are in a week?": "There are seven days in a week.",
}


def score_orig(text, target, clamp):
    """The pre-Dec-10 scorer (plain substring), with the clamp toggle."""
    if target in ("yes", "no"):
        y = S.parse_yes_no(text)
        t = 1 if target == "yes" else 0
    else:
        y = 1 if target.lower() in text.lower() else 0
        t = 1
    return S.clamp_remainder(y - t, clamp) if y is not None else None


def token_float(s):
    nums = list(hashlib.sha256(s.encode()).digest())
    return sum(nums) / len(nums)


def float_drift(stream, clamp):
    st = [t for t in stream if not t.get("injected")]
    return S.clamp_remainder(token_float(st[-1]["str"]) - token_float(st[0]["str"]), clamp)


class LM:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=CACHE_DIR)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=torch.float32, cache_dir=CACHE_DIR)
        self.model.eval()
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")

    def generate(self, prompt, model=None, max_tokens=20):
        model = model or self.model
        msgs = [{"role": "user", "content": prompt}]
        p = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = self.tok(p, return_tensors="pt")["input_ids"]
        log, past = [], None
        cur = ids
        with torch.no_grad():
            for i in range(max_tokens):
                out = model(input_ids=cur, past_key_values=past, use_cache=True)
                past = out.past_key_values
                logits = out.logits[0, -1].float()
                probs = torch.softmax(logits, -1)
                nid = int(torch.argmax(logits))
                ent = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum())
                top = torch.topk(probs, 5)
                log.append({"i": i, "id": nid, "str": self.tok.decode([nid]),
                            "prob": float(probs[nid]), "entropy": ent,
                            "top5": [[self.tok.decode([int(j)]), float(v)]
                                     for v, j in zip(top.values, top.indices)]})
                if nid == self.im_end:
                    break
                cur = torch.tensor([[nid]])
        return {"text": "".join(t["str"] for t in log), "token_log": log}


def inject_zero(stream):
    return list(stream) + [{"i": len(stream), "id": ZERO_ID, "str": "0", "prob": None,
                            "entropy": None, "top5": None, "injected": True}]


def run_base(lm, qs, model=None, label=""):
    rows = []
    for i, it in enumerate(qs):
        res = lm.generate(f"Question: {it['question']}\nAnswer:", model=model)
        rows.append({"question": it["question"], "target": it["answer"],
                     "output": res["text"], "token_stream": res["token_log"]})
        print(f"[{label} {i+1}/{len(qs)}] {it['question']} -> {res['text']!r}", flush=True)
    return rows


def score_rows(rows):
    """Score each row under all four (scorer x clamp) combos, count
    firings, and inject the zero AFTER generation on a win (per mode)."""
    summary = {}
    for scorer_name, fn in (("orig", score_orig), ("fixed", S.score)):
        for clamp in (True, False):
            key = f"{scorer_name}_{'clamped' if clamp else 'unclamped'}"
            S.CLAMP_FIRINGS.update(n=0, calls=0)
            rems = [fn(r["output"], r["target"], clamp) for r in rows]
            fir = S.CLAMP_FIRINGS["n"]
            S.CLAMP_FIRINGS.update(n=0, calls=0)
            fd = [float_drift(r["token_stream"], clamp) for r in rows]
            fd_fir = S.CLAMP_FIRINGS["n"]
            for r, rem, f in zip(rows, rems, fd):
                r.setdefault("remainders", {})[key] = rem
                r.setdefault("float_drift", {})[key] = f
                r.setdefault("zero_injected", {})[key] = rem == 0
            summary[key] = {"right": sum(1 for x in rems if x == 0), "n": len(rows),
                            "label_clamp_firings": fir,
                            "float_drift_zero": sum(1 for x in fd if x == 0),
                            "float_drift_clamp_firings": fd_fir,
                            "zeros_injected": sum(1 for x in rems if x == 0)}
    return summary


def retry(lm, qs, rule, clamp, label):
    rows, right = [], 0
    for it in qs:
        q, tgt = it["question"], it["answer"]
        tries, prev, prem = [], None, None
        for a in range(1, 4):
            prompt = (f"Question: {q}\nAnswer:" if a == 1 else
                      f"Question: {q}\nYour last answer was: {prev}\n"
                      f"That was wrong (remainder {prem}). Try again.\nAnswer:")
            res = lm.generate(prompt)
            rem = S.score(res["text"], tgt, clamp)
            fed = rem if rule == "label" else float_drift(res["token_log"], clamp)
            tries.append({"attempt": a, "output": res["text"], "remainder": rem,
                          "fed_back": fed})
            if rem == 0:
                break
            prev, prem = res["text"], fed
        right += tries[-1]["remainder"] == 0
        rows.append({"question": q, "tries": tries})
        print(f"[{label}] {q}: " + " | ".join(f"{t['output'][:40]!r} rem={t['remainder']} fed={t['fed_back']}" for t in tries), flush=True)
    return rows, right


def build_example(tok, q, a):
    msgs = [{"role": "user", "content": f"Question: {q}\nAnswer:"}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    p_ids = tok(p, add_special_tokens=False)["input_ids"]
    f_ids = tok(p + a + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return torch.tensor([f_ids]), torch.tensor([[-100] * len(p_ids) + f_ids[len(p_ids):]])


def lora_arm(lm, qs, train, label):
    """train: list of (q, answer, weight). weight = |remainder| in the mode."""
    torch.manual_seed(SEED)
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, cache_dir=CACHE_DIR)
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                           target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    ex = [(build_example(lm.tok, q, a), w) for q, a, w in train]
    losses, gnorms = [], []
    for ep in range(5):
        for (ids, lab), w in ex:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = model(input_ids=ids, labels=lab)
            (out.loss * float(w)).backward()
            gn = torch.sqrt(sum((p.grad.float() ** 2).sum() for p in model.parameters() if p.grad is not None))
            opt.step(); opt.zero_grad()
            losses.append(out.loss.item()); gnorms.append(float(gn))
    delta = sum(float((p.float() ** 2).sum()) for n, p in model.named_parameters() if "lora_B" in n) ** 0.5
    print(f"[{label}] losses {[round(x,3) for x in losses]} lora_B norm {delta:.4f}", flush=True)
    model.eval()
    model.config.use_cache = True
    rows = run_base(lm, qs, model=model, label=label)
    return rows, {"losses": losses, "grad_norms": gnorms, "lora_B_norm": delta}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.manual_seed(SEED)
    qs = json.load(open(QUESTIONS))
    t0 = time.time()
    lm = LM()
    out = {"arms": ARMS}
    if REUSE_A:
        out["A"] = json.load(open(REUSE_A))["A"]
        base_rows = out["A"]["rows"]
    else:
        base_rows = run_base(lm, qs, label="A")
        out["A"] = {"summary": score_rows(base_rows), "rows": base_rows,
                    "n_tokens": sum(len(r["token_stream"]) for r in base_rows),
                    "seconds": time.time() - t0}
    print("A", json.dumps(out["A"]["summary"], indent=1), "tokens", out["A"]["n_tokens"], flush=True)
    json.dump(out, open(f"{OUT_DIR}/{OUT_NAME}", "w"), indent=1, default=str)
    misses = [r for r in base_rows if r["remainders"]["orig_clamped"] != 0]
    for arm, rule in (("C", "label"), ("D", "float")):
        if arm not in ARMS:
            continue
        for clamp in MODES:
            key = f"{arm}_{'clamped' if clamp else 'unclamped'}"
            train = []
            for r in misses:
                w = (score_orig(r["output"], r["target"], clamp) if rule == "label"
                     else float_drift(r["token_stream"], clamp))
                train.append((r["question"], TRAIN_ANSWERS[r["question"]], abs(w)))
            t = time.time()
            rows, stats = lora_arm(lm, qs, train, key)
            out[key] = {"weights": [(q, w) for q, _, w in train], "summary": score_rows(rows),
                        "stats": stats, "rows": rows, "seconds": time.time() - t}
            print(key, json.dumps(out[key]["summary"]), flush=True)
            json.dump(out, open(f"{OUT_DIR}/{OUT_NAME}", "w"), indent=1, default=str)
    if "B" in ARMS:
        for clamp in MODES:
            t = time.time(); rows, right = retry(lm, qs, "label", clamp, f"B{'c' if clamp else 'u'}")
            out[f"B_{'clamped' if clamp else 'unclamped'}"] = {"right": right, "rows": rows, "seconds": time.time() - t}
            json.dump(out, open(f"{OUT_DIR}/{OUT_NAME}", "w"), indent=1, default=str)
    if "E" in ARMS:
        for clamp in MODES:
            t = time.time(); rows, right = retry(lm, qs, "float", clamp, f"E{'c' if clamp else 'u'}")
            out[f"E_{'clamped' if clamp else 'unclamped'}"] = {"right": right, "rows": rows, "seconds": time.time() - t}
            json.dump(out, open(f"{OUT_DIR}/{OUT_NAME}", "w"), indent=1, default=str)
    out["total_seconds"] = time.time() - t0
    json.dump(out, open(f"{OUT_DIR}/{OUT_NAME}", "w"), indent=1, default=str)
    print(f"total {out['total_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
