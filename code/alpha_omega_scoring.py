"""Shared alpha-to-omega scorer (bench/alpha-to-omega.md).

Fixed Dec 10, 2026: a number and its word are the same answer.
Yes/no scoring is unchanged. Accents are stripped on both sides
for the substring match, so "Brasília" counts for "brasilia".

New scripts should import score() from here instead of keeping
their own copy.
"""
import re
import unicodedata

ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven",
        "eight", "nine", "ten", "eleven", "twelve", "thirteen",
        "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
        "nineteen"]
TENS = {20: "twenty", 30: "thirty", 40: "forty", 50: "fifty",
        60: "sixty", 70: "seventy", 80: "eighty", 90: "ninety"}


def num_to_words(n):
    """Integer 0-99 -> word forms, e.g. 54 -> ['fifty-four', 'fifty four']."""
    if n < 0 or n > 99:
        return []
    if n < 20:
        return [ONES[n]]
    tens, ones = divmod(n, 10)
    base = TENS[tens * 10]
    if ones == 0:
        return [base]
    return [f"{base}-{ONES[ones]}", f"{base} {ONES[ones]}"]


def words_to_num(text):
    """Number word(s) -> int, e.g. 'fifty-four' -> 54. None if not a number."""
    t = text.strip().lower().replace("-", " ")
    if t in ONES:
        return ONES.index(t)
    parts = t.split()
    if len(parts) == 2:
        tens = {v: k for k, v in TENS.items()}
        if parts[0] in tens and parts[1] in ONES:
            return tens[parts[0]] + ONES.index(parts[1])
    return None


def number_forms(target):
    """All accepted forms of a numeric target: digit + word forms."""
    t = target.strip().lower()
    if t.isdigit():
        n = int(t)
    else:
        n = words_to_num(t)
    if n is None:
        return [target]
    return [str(n)] + num_to_words(n)


def _contains(text, form):
    """Word-boundary match, so 'one' doesn't match 'someone' and
    '15' doesn't match '150'."""
    return re.search(r"\b" + re.escape(form) + r"\b", text,
                     re.IGNORECASE) is not None


# Unclamped variant (branch unclamped-remainder, Dec 10 2026): set
# CLAMP = False (or env ALPHA_OMEGA_CLAMP=0) to let the raw remainder
# pass through. CLAMP_FIRINGS counts how often the clamp actually
# changed a value (|r| > 1), whichever mode is on.
import os

CLAMP = os.environ.get("ALPHA_OMEGA_CLAMP", "1") != "0"
CLAMP_FIRINGS = {"n": 0, "calls": 0}


def clamp_remainder(r, clamp=None):
    clamp = CLAMP if clamp is None else clamp
    CLAMP_FIRINGS["calls"] += 1
    if r > 1 or r < -1:
        CLAMP_FIRINGS["n"] += 1
    if not clamp:
        return r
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


def strip_accents(text):
    """'Brasília' -> 'brasilia', so an accented answer still matches."""
    return "".join(
        c for c in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(c))


def score(text, target, clamp=None):
    """Remainder vs target. Yes/no: first yes/no word. Open: 1 if the
    target appears in the text, else 0. Numeric targets also accept
    their digit/word equivalents, matched on word boundaries so
    '15' doesn't match '150' and 'one' doesn't match 'someone'.
    Non-numeric targets keep plain substring matching, so 'moo'
    still matches 'mooing'."""
    if target in ("yes", "no"):
        y = parse_yes_no(text)
        t = 1 if target == "yes" else 0
    else:
        n = int(target) if target.strip().isdigit() else words_to_num(target)
        if n is not None:
            y = 1 if any(_contains(text, form)
                         for form in number_forms(target)) else 0
        else:
            y = 1 if target.lower() in strip_accents(text).lower() else 0
        t = 1
    return clamp_remainder(y - t, clamp) if y is not None else None


if __name__ == "__main__":
    checks = [
        ("There are 7 days in a week.", "seven", 0),
        ("There are seven days in a week.", "seven", 0),
        ("There are 12 months in a year.", "twelve", 0),
        ("A triangle has three sides.", "3", 0),
        ("A triangle has 3 sides.", "3", 0),
        ("9 times 6 is 54.", "54", 0),
        ("9 times 6 is fifty-four.", "54", 0),
        ("9 times 6 is fifty four.", "54", 0),
        ("A spider has eight legs.", "8", 0),
        ("Cows give us milk.", "milk", 0),
        ("Cows give us cheese.", "milk", -1),
        ("Yes, ice is cold.", "yes", 0),
        ("No, dogs do not meow.", "no", 0),
        ("There are 150 days.", "15", -1),
        ("Someone said so.", "one", -1),
        ("The capital of Brazil is Brasília.", "brasilia", 0),
        ("The capital of Brazil is Brasilia.", "brasilia", 0),
    ]
    bad = 0
    for text, target, want in checks:
        got = score(text, target)
        mark = "ok" if got == want else "FAIL"
        if got != want:
            bad += 1
        print(f"{mark}: score({text!r}, {target!r}) = {got} (want {want})")
    print("FAILURES:", bad)
