"""Re-score the finished question run under the new remainder rule
(bench/alpha-to-omega.md).

New rule: the remainder is NOT the difference to the target answer.
It is the difference from the last token's float, and the seed float
token is the target. Seed = the stream's first token (alpha), last =
the stream's final token (omega). Remainder = clamp(last_float -
seed_float, -1, 1). A token's float is the draft's transform:
sha256 -> 32 byte-numbers -> mean.

Uses the PRE-injection results, so the injected zero token is not
counted as the model's last token.
"""
import hashlib
import json

RESULTS_PATH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/alpha_omega_question_results_pre_inject.json"
OUT_PATH = "/home/hatch/workspace/ai-theory/tangent_experiment/bench/alpha_omega_rescore_results.json"


def token_float(tok_str):
    nums = list(hashlib.sha256(tok_str.encode()).digest())
    return sum(nums) / len(nums)


def clamp_remainder(r):
    if r > 1:
        return 1
    if r < -1:
        return -1
    return r


def main():
    with open(RESULTS_PATH) as f:
        results = json.load(f)
    out = []
    counts = {"-1": 0, "0": 0, "1": 0}
    for entry in results:
        stream = entry["token_stream"]
        seed_tok = stream[0]["str"]
        last_tok = stream[-1]["str"]
        seed_float = token_float(seed_tok)
        last_float = token_float(last_tok)
        rem = clamp_remainder(last_float - seed_float)
        counts["-1" if rem < 0 else ("0" if rem == 0 else "1")] += 1
        out.append({
            "question": entry["question"],
            "target": entry["target"],
            "seed_token": seed_tok,
            "seed_float": seed_float,
            "last_token": last_tok,
            "last_float": last_float,
            "old_remainder": entry["remainder"],
            "new_remainder": rem,
        })
        print(f"{entry['question']} | seed {seed_tok!r} {seed_float:.2f} -> "
              f"last {last_tok!r} {last_float:.2f} | "
              f"diff {last_float - seed_float:+.2f} -> remainder {rem} "
              f"(old {entry['remainder']})")
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nnew remainder signs: negative: {counts['-1']}, zero: {counts['0']}, "
          f"positive: {counts['1']} (of {len(results)}) -> {OUT_PATH}")


if __name__ == "__main__":
    main()
