"""Alpha-to-omega residual run (bench/alpha-to-omega.md).

The residual becomes the new target: we aren't after the target
anymore, we're after the error signal.

- Residuals come from the FIRST run (alpha_omega_question_results_
  pre_inject.json): each question's remainder against its answer.
  28 zeros, -1 for ice cold, +1 for dogs meow, -1 for grass color,
  -1 for days in a week.
- The new target is that array of residuals. Fresh LoRA (same config
  as the backprop round) trains the model, given each question, to
  output its residual ("0", "-1", or "1") instead of the answer.
- Eval: the model outputs a residual per question; the new remainder
  is (output residual - target residual), clamped to [-1, 1].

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
RUN1_PATH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/alpha_omega_question_results_pre_inject.json"
ADAPTER_PATH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/alpha_omega_residual_lora"
OUT_PATH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/alpha_omega_residual_eval.json"
EPOCHS = 3
LR = 1e-4


def clamp_remainder(r):
    if r > 1:
        return 1
    if r < -1:
        return -1
    return r


def parse_residual(text):
    m = re.search(r"(?<!\d)(-1|0|1)(?!\d)", text)
    if not m:
        return None
    return int(m.group(1))


def build_example(tok, question, residual):
    msgs = [{"role": "user", "content": f"Question: {question}\nAnswer:"}]
    prompt = tok.apply_chat_template(msgs, tokenize=False,
                                     add_generation_prompt=True)
    completion = str(residual) + "<|im_end|>"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(prompt + completion, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return torch.tensor([f_ids]), torch.tensor([labels])


def main():
    t0 = time.time()
    run1 = json.load(open(RUN1_PATH))
    residuals = [e["remainder"] for e in run1]
    print(f"run-1 residual array: {residuals}", flush=True)
    with open(QUESTIONS_PATH) as f:
        qs = json.load(f)
    assert len(qs) == len(residuals), "question/residual count mismatch"

    tok = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=CACHE_DIR)
    print("loading base model ...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, cache_dir=CACHE_DIR)
    base.config.use_cache = False
    cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                     target_modules=["q_proj", "v_proj"],
                     task_type="CAUSAL_LM")
    model = get_peft_model(base, cfg)
    model.print_trainable_parameters()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR)

    examples = [build_example(tok, item["question"], residuals[i])
                for i, item in enumerate(qs)]
    step = 0
    for epoch in range(EPOCHS):
        for input_ids, labels in examples:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = model(input_ids=input_ids, labels=labels)
            out.loss.backward()
            opt.step()
            opt.zero_grad()
            step += 1
            if step % 16 == 0 or step == 1:
                print(f"step {step} (epoch {epoch + 1}) loss "
                      f"{out.loss.item():.4f}", flush=True)
    print(f"training done in {time.time() - t0:.0f}s, saving adapter ...",
          flush=True)
    model.save_pretrained(ADAPTER_PATH)

    model.eval()
    results = []
    n_right = 0
    n_scored = 0
    for i, item in enumerate(qs):
        q = item["question"]
        target_res = residuals[i]
        msgs = [{"role": "user", "content": f"Question: {q}\nAnswer:"}]
        prompt = tok.apply_chat_template(msgs, tokenize=False,
                                         add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt")["input_ids"]
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            gen = model.generate(ids, max_new_tokens=20, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(gen[0][ids.shape[1]:], skip_special_tokens=True)
        out_res = parse_residual(text)
        rem = (clamp_remainder(out_res - target_res)
               if out_res is not None else None)
        if rem is not None:
            n_scored += 1
            if rem == 0:
                n_right += 1
        results.append({"question": q, "target_residual": target_res,
                        "output": text, "output_residual": out_res,
                        "remainder": rem})
        print(f"[{i + 1}/{len(qs)}] {q} -> {text!r} "
              f"output_res={out_res} target_res={target_res} "
              f"remainder={rem}", flush=True)
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=1)
    print(f"residuals matched: {n_right}/{n_scored} remainder 0", flush=True)
    print(f"total time: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
