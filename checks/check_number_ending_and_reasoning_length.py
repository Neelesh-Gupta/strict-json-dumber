"""Check two details of the answer-first vs reasoning-first experiment (part 5).

1. Does the score depend on how an answer-first number may end? The main code lets a comma end it,
   because another field follows. An earlier version allowed only "}". Here that old rule is put
   back, to see which answers change and whether the score does.
2. How many tokens of reasoning does the reasoning-first run write before its answer?

Run from the repo root: python checks/check_number_ending_and_reasoning_length.py
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

MAIN = Path(__file__).resolve().parents[1] / "strict_json_dumber.py"
DIGIT_LIMIT = 5  # the main code stops a number after this many digits

# Load setup, the helpers, the model and the decoder from the main file, without its part 5 run.
parts = [p for p in re.split(r"^# %%.*$", MAIN.read_text(encoding="utf-8"), flags=re.M) if p.strip()]
decoder_only, _ = parts[4].split("results = {}")
g: dict = {}
for source in (parts[0].replace("%pip", "#"), parts[1], parts[3], decoder_only):
    exec(source, g)
tok = g["tok"]

comma_rule = g["END_MASK"][True]
brace_rule = g["DIGIT_MASK"].clone()
brace_rule[g["CLOSE"]] = True


def answer_first(question: str, end_mask) -> int:
    """Run the main decoder answer-first with the given rule for ending the number."""
    g["END_MASK"][True] = end_mask
    prediction, _ = g["json_generate"](question, True)
    return prediction


print("\n== check 1: does the rule for ending the number change the score?")
right = {"comma": 0, "brace": 0}
at_limit = {"comma": 0, "brace": 0}
for question, answer in g["PROBLEMS"]:
    row = {"comma": answer_first(question, comma_rule), "brace": answer_first(question, brace_rule)}
    for rule, prediction in row.items():
        right[rule] += prediction == answer
        at_limit[rule] += len(str(prediction)) >= DIGIT_LIMIT
    print(f"true {answer:>3} | comma ends it (main code) {row['comma']:>5} | only }} ends it (old rule) {row['brace']:>5}", flush=True)
g["END_MASK"][True] = comma_rule
total = len(g["PROBLEMS"])
print(f"comma ends it: {right['comma']}/{total} correct, {at_limit['comma']}/{total} reached the {DIGIT_LIMIT}-digit limit")
print(f"only }} ends it: {right['brace']}/{total} correct, {at_limit['brace']}/{total} reached the {DIGIT_LIMIT}-digit limit")

print("\n== check 2: reasoning tokens before the answer")
lengths = []
for question, _ in g["PROBLEMS"]:
    _, text = g["json_generate"](question, False)
    reasoning = text.split('"reasoning": "', 1)[1].rsplit('", "answer"', 1)[0]
    lengths.append(len(tok(reasoning, add_special_tokens=False).input_ids))
print(f"problem 1: {lengths[0]} tokens | all {total}: {min(lengths)} to {max(lengths)}")
