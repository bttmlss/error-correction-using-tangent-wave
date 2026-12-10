"""Inject a zero in the token stream when they win (bench/alpha-to-omega.md).

Post-process for alpha_omega_question_results.json: for every entry
where the model won (remainder == 0), append the "0" token (id 15) to
that entry's token stream, marked injected, and set zero_injected true.
Keeps a backup of the pre-injection results.
"""
import json
import shutil

RESULTS_PATH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/alpha_omega_question_results.json"
BACKUP_PATH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/alpha_omega_question_results_pre_inject.json"
ZERO_ID = 15


def main():
    shutil.copyfile(RESULTS_PATH, BACKUP_PATH)
    with open(RESULTS_PATH) as f:
        results = json.load(f)
    n_injected = 0
    for entry in results:
        if entry.get("remainder") == 0:
            stream = entry.setdefault("token_stream", [])
            stream.append({
                "i": len(stream),
                "id": ZERO_ID,
                "str": "0",
                "prob": None,
                "entropy": None,
                "top5": None,
                "injected": True,
            })
            entry["zero_injected"] = True
            n_injected += 1
        else:
            entry["zero_injected"] = False
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=1, default=str)
    print(f"injected zero (id {ZERO_ID}) into {n_injected}/{len(results)} "
          f"winning entries -> {RESULTS_PATH}")
    print(f"backup (pre-injection) -> {BACKUP_PATH}")


if __name__ == "__main__":
    main()
