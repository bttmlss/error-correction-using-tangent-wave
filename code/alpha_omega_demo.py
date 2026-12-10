"""Demo run of the alpha-to-omega draft (bench/alpha-to-omega.md).

Each word -> sha256 hash -> hash bytes as a set of numbers (0-255)
-> add them up, divide by how many there are -> a single float.
Demo sentence: Adrian's what-if, "what if P equaled NP".
Local only, no model, no GPU.
"""
import hashlib

SENTENCE = "what if P equaled NP"


def word_float(word):
    digest = hashlib.sha256(word.encode()).digest()
    nums = list(digest)  # each byte is a number 0-255
    mean = sum(nums) / len(nums)
    return digest.hex(), nums, mean


print(f"sentence: {SENTENCE!r}\n")
floats = []
for word in SENTENCE.split():
    hexed, nums, mean = word_float(word)
    floats.append(mean)
    print(f"word: {word!r}")
    print(f"  hash: {hexed}")
    print(f"  numbers ({len(nums)}): {nums}")
    print(f"  add up: {sum(nums)}, divide by {len(nums)} -> float: {mean}")
    print()
print(f"alpha (first word float): {floats[0]}")
print(f"omega (last word float): {floats[-1]}")
print()
print("remainder clamp: over 1 -> 1, under -1 -> -1")


def clamp_remainder(r):
    if r > 1:
        return 1
    if r < -1:
        return -1
    return r


for r in [2.5, -3.7, 0.4, 1.0, -1.0, 0.0]:
    print(f"  remainder {r} -> {clamp_remainder(r)}")
