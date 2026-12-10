"""MMLU subset prep: 3 questions per subject from the cais/mmlu
test split (57 subjects -> 171 questions), saved to mmlu_subset.json.

Deterministic: first 3 questions per subject in dataset order.
Run once; the eval script reads the JSON.
"""
import json
from collections import defaultdict

from datasets import load_dataset

BENCH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench"
PER_SUBJECT = 3


def main():
    print("loading cais/mmlu test split ...", flush=True)
    ds = load_dataset("cais/mmlu", "all", split="test")
    by_subject = defaultdict(list)
    for row in ds:
        by_subject[row["subject"]].append(row)
    subset = []
    for subject in sorted(by_subject):
        for row in by_subject[subject][:PER_SUBJECT]:
            subset.append({
                "subject": subject,
                "question": row["question"],
                "choices": list(row["choices"]),
                "answer": int(row["answer"]),
            })
    with open(f"{BENCH}/mmlu_subset.json", "w") as f:
        json.dump(subset, f, indent=1)
    print(f"{len(subset)} questions across "
          f"{len(by_subject)} subjects -> mmlu_subset.json", flush=True)


if __name__ == "__main__":
    main()
