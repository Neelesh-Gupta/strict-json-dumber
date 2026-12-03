"""Check two details of the answer-first vs reasoning-first experiment (part 5).

1. The main code lets an answer-first number end only with "}". But in that schema another field
   follows, so a comma is the natural ending. Here the comma is allowed too. Does the score change?
2. How many tokens of reasoning does the reasoning-first run write before its answer?

Run from the repo root: python checks/check_number_ending_and_reasoning_length.py
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

MAIN = Path(__file__).resolve().parents[1] / "strict_json_dumber.py"
MAX_DIGITS = 12

# Load setup, the helpers, the model and the decoder from the main file, without its part 5 run.
parts = [p for p in re.split(r"^# %%.*$", MAIN.read_text(encoding="utf-8"), flags=re.M) if p.strip()]
decoder_only, _ = parts[4].split("results = {}")
g: dict = {}
for source in (parts[0].replace("%pip", "#"), parts[1], parts[3], decoder_only):
    exec(source, g)
torch, tok, model = g["torch"], g["tok"], g["model"]

ENDINGS = {g["CLOSE"], *(i for i, piece in enumerate(g["pieces"]) if piece.startswith(","))}
END_MASK = g["DIGIT_MASK"].clone()
END_MASK[list(ENDINGS)] = True


@torch.no_grad()
def answer_first_comma_allowed(question: str) -> tuple[str, bool]:
    """Greedy answer-first decoding where a comma or "}" may end the number. Returns (digits, ended)."""
    text = g["chat"](question, g["ANSWER_FIRST"]) + '{"answer": '
    out = model(**tok(text, return_tensors="pt"), use_cache=True)
    digits = ""
    while len(digits) < MAX_DIGITS:
        mask = END_MASK if digits else g["DIGIT_MASK"]
        nxt = int(out.logits[0, -1].masked_fill(~mask, float("-inf")).argmax())
        if nxt in ENDINGS:
            return digits, True
        digits += str(g["DIGIT_IDS"].index(nxt))
        out = model(input_ids=torch.tensor([[nxt]]), past_key_values=out.past_key_values, use_cache=True)
    return digits, False


print("\n== check 1: may a comma end the number?")
n_main = n_comma = n_cap = n_ended = 0
for question, answer in g["PROBLEMS"]:
    main, _ = g["json_generate"](question, True)
    digits, ended = answer_first_comma_allowed(question)
    n_main += main == answer
    n_comma += int(digits) == answer
    n_cap += len(str(main)) == 5
    n_ended += ended
    print(f"true {answer:>3} | main code {main:>5} | comma allowed {digits:>5}", flush=True)
total = len(g["PROBLEMS"])
print(f"main code: {n_main}/{total} correct, {n_cap}/{total} reached the 5-digit limit")
print(f"comma allowed: {n_comma}/{total} correct, {n_ended}/{total} ended on their own")

print("\n== check 2: reasoning tokens before the answer")
lengths = []
for question, _ in g["PROBLEMS"]:
    _, text = g["json_generate"](question, False)
    reasoning = text.split('"reasoning": "', 1)[1].rsplit('", "answer"', 1)[0]
    lengths.append(len(tok(reasoning, add_special_tokens=False).input_ids))
print(f"problem 1: {lengths[0]} tokens | all {total}: {min(lengths)} to {max(lengths)}")
