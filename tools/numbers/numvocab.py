"""One number-word vocabulary for English spoken-form labels (shared by the marker, the label-form gate, the census and the label gates).
NUMBER_WORDS: every word that is part of a spoken number reading ('point' and 'nought' included, 'trillion' included).
'oh' is a number word only next to a number word or after double / triple / quadruple, never a clause-initial 'Oh,' (is_number_token).
  python3 numvocab.py   (runs the self-tests)"""
import re

UNITS = "zero one two three four five six seven eight nine".split()
TEENS = "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
SCALES = "hundred thousand million billion trillion".split()
EXTRA = ["point", "nought"]
NUMBER_WORDS = frozenset(UNITS + TEENS + TENS + SCALES + EXTRA)
MULTIPLIERS = frozenset({"double", "triple", "quadruple", "quintuple", "treble"})
DIGIT_WORDS = frozenset(UNITS + ["oh", "nought"])
BREAK = re.compile(r"[.,;:!?]+$")


def core(tok):
    """lowercase word without surrounding quotes / brackets / punctuation"""
    return re.sub(r"^[\"'(\[]+|[\"')\].,;:!?]+$", "", tok).lower()


def is_number_token(toks, i):
    """toks = raw whitespace tokens of a label. 'oh' counts when the previous token is a number word or a multiplier with NO break mark
    between them (after a mark it is clause-initial: an interjection), or when the next token is a number word and 'oh' is not clause-initial"""
    if i < 0 or i >= len(toks): return False
    w = core(toks[i])
    if w in NUMBER_WORDS: return True
    if w != "oh": return False
    prev_ok = i > 0 and (core(toks[i - 1]) in NUMBER_WORDS or core(toks[i - 1]) in MULTIPLIERS) and not BREAK.search(toks[i - 1])
    clause_initial = i == 0 or bool(re.search(r"[.!?]$", toks[i - 1]))
    next_ok = i + 1 < len(toks) and core(toks[i + 1]) in NUMBER_WORDS and not BREAK.search(toks[i]) and not clause_initial
    return prev_ok or next_ok


if __name__ == "__main__":
    t = "code two eight oh five double oh twenty".split()
    assert is_number_token(t, 3) and is_number_token(t, 6) and not is_number_token(t, 5)
    t = "zero. Oh, that explains it".split(); assert not is_number_token(t, 1)
    t = "Oh, two of them".split(); assert not is_number_token(t, 0) and is_number_token(t, 1)
    t = "room oh five".split(); assert is_number_token(t, 1)
    assert {"trillion", "nought", "point"} <= NUMBER_WORDS
    print("numvocab self-tests passed")
