"""Alpha-to-omega bank run (bench/alpha-to-omega.md).

Run the model (Qwen2.5-1.5B-Instruct, local CPU) using random words
until its bank fills up.

- Random words: sampled from the model's own vocabulary, kept only when
  they decode to a clean lowercase word (a-z, 3+ letters).
- Bank size: 501 (Adrian's binary-evolution bank size).
- Per word: the draft's transform (sha256 -> 32 byte-numbers -> mean ->
  single float) plus the model's next-token prediction for that word.
- Bank entry: {word, float, next_token, next_token_id}.
- The error-sign step is NOT in this run: it needs the target, which is
  still open in the draft.

Local only, no GPU. Run with the bench venv python.
"""
import hashlib
import json
import random
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
CACHE_DIR = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/hf_cache"
BANK_SIZE = 501
SEED = 20262022
BATCH = 32
OUT_PATH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/alpha_omega_bank.json"

WORD_RE = re.compile(r"^[a-z]{3,}$")


def word_float(word):
    digest = hashlib.sha256(word.encode()).digest()
    nums = list(digest)
    return sum(nums) / len(nums)


def main():
    t0 = time.time()
    print("loading tokenizer + model ...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=CACHE_DIR)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, cache_dir=CACHE_DIR
    )
    model.eval()
    print(f"model loaded in {time.time() - t0:.0f}s", flush=True)

    print("scanning vocab for clean words ...", flush=True)
    vocab = tok.get_vocab()
    candidates = set()
    for token, tid in vocab.items():
        text = tok.decode([tid]).strip().lower()
        if WORD_RE.match(text):
            candidates.add(text)
    candidates = sorted(candidates)
    print(f"clean-word candidates in vocab: {len(candidates)}", flush=True)

    rng = random.Random(SEED)
    words = rng.sample(candidates, BANK_SIZE)
    print(f"sampled {len(words)} random words (seed {SEED})", flush=True)

    bank = []
    with torch.no_grad():
        for start in range(0, len(words), BATCH):
            chunk = words[start:start + BATCH]
            enc = tok(chunk, return_tensors="pt", padding=True)
            lengths = enc["attention_mask"].sum(dim=1)
            out = model(**enc)
            logits = out.logits
            for i, word in enumerate(chunk):
                last = lengths[i].item() - 1
                top_id = int(logits[i, last].argmax())
                bank.append({
                    "word": word,
                    "float": word_float(word),
                    "next_token": tok.decode([top_id]),
                    "next_token_id": top_id,
                })
            print(f"  bank {len(bank)}/{BANK_SIZE}", flush=True)

    with open(OUT_PATH, "w") as f:
        json.dump(bank, f, indent=1)
    print(f"bank full: {len(bank)}/{BANK_SIZE} entries -> {OUT_PATH}", flush=True)
    print(f"total time: {time.time() - t0:.0f}s", flush=True)
    print("sample entries:", flush=True)
    for entry in bank[:5]:
        print(f"  {entry}", flush=True)


if __name__ == "__main__":
    main()
