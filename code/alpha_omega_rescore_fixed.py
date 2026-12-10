"""Re-score all saved alpha-to-omega evals with the fixed scorer
(alpha_omega_scoring.py: digits and number words count the same).

Prints old vs new counts per file and which questions flipped.
Writes a summary to alpha_omega_rescore_fixed.json. Read-only on
the saved evals - it does not rewrite them.
"""
import json

from alpha_omega_scoring import score

BENCH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench"

FILES = [
    ("set 1 base (first loop)", "alpha_omega_question_results_pre_inject.json"),
    ("set 1 plain LoRA", "alpha_omega_lora_eval.json"),
    ("set 1 meridian LoRA", "alpha_omega_meridian_eval.json"),
    ("set 1 chained r1 plain", "alpha_omega_chain_r1_plain_eval.json"),
    ("set 2 base", "alpha_omega_set2_base_eval.json"),
    ("set 2 adapter", "alpha_omega_set2_adapter_eval.json"),
    ("set 3 base", "alpha_omega_set3_base_eval.json"),
    ("set 3 adapter", "alpha_omega_set3_adapter_eval.json"),
]


def main():
    summary = {}
    for label, name in FILES:
        path = f"{BENCH}/{name}"
        with open(path) as f:
            entries = json.load(f)
        old_right = sum(1 for e in entries if e["remainder"] == 0)
        new_right = 0
        flips = []
        for e in entries:
            new_rem = score(e["output"], e["target"])
            if new_rem == 0:
                new_right += 1
            if new_rem != e["remainder"]:
                flips.append({"question": e["question"],
                              "target": e["target"],
                              "output": e["output"],
                              "old": e["remainder"], "new": new_rem})
        print(f"{label}: {old_right}/{len(entries)} -> "
              f"{new_right}/{len(entries)}", flush=True)
        for fl in flips:
            print(f"  flip: {fl['question']!r} target={fl['target']!r} "
                  f"output={fl['output']!r} {fl['old']} -> {fl['new']}",
                  flush=True)
        summary[label] = {"file": name, "old": old_right,
                          "new": new_right, "n": len(entries),
                          "flips": flips}
    with open(f"{BENCH}/alpha_omega_rescore_fixed.json", "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
