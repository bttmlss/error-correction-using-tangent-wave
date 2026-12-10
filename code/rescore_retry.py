"""Re-score the retry run under the new remainder rule
(bench/alpha-to-omega.md): remainder = clamp(last token's float -
seed token's float), seed = stream's first token, last = stream's
final token. Injected zero tokens are excluded (they are our mark,
not the model's token). Reports per try and per question (last try).
"""
import hashlib
import json

RESULTS_PATH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/alpha_omega_retry_results.json"
OUT_PATH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/alpha_omega_retry_rescore.json"


def token_float(tok_str):
    nums = list(hashlib.sha256(tok_str.encode()).digest())
    return sum(nums) / len(nums)


def clamp_remainder(r):
    if r > 1:
        return 1
    if r < -1:
        return -1
    return r


def new_remainder(token_stream):
    stream = [t for t in token_stream if not t.get("injected")]
    seed_float = token_float(stream[0]["str"])
    last_float = token_float(stream[-1]["str"])
    return clamp_remainder(last_float - seed_float)


def main():
    with open(RESULTS_PATH) as f:
        results = json.load(f)
    out = []
    n_try_zero = 0
    n_try_total = 0
    n_q_zero = 0
    for entry in results:
        tries = []
        for tr in entry["tries"]:
            rem = new_remainder(tr["token_stream"])
            n_try_total += 1
            if rem == 0:
                n_try_zero += 1
            tries.append({
                "attempt": tr["attempt"],
                "new_remainder": rem,
                "old_remainder": tr["remainder"],
            })
        final_rem = tries[-1]["new_remainder"]
        if final_rem == 0:
            n_q_zero += 1
        out.append({
            "question": entry["question"],
            "tries": tries,
            "final_new_remainder": final_rem,
            "reached_zero_new_rule": final_rem == 0,
        })
        print(f"{entry['question']}: " +
              ", ".join(f"try {t['attempt']} new={t['new_remainder']} "
                        f"(old {t['old_remainder']})" for t in tries))
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nnew rule: {n_try_zero}/{n_try_total} tries at exactly 0; "
          f"{n_q_zero}/{len(results)} questions ended at 0 -> {OUT_PATH}")


if __name__ == "__main__":
    main()
