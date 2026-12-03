# %% Setup: pinned installs, imports, seeds
%pip install -q "torch==2.13.0" "numpy==2.3.3" "matplotlib==3.10.8" "transformers==5.22.2"
import json, random, textwrap
import numpy as np
import torch
import matplotlib.pyplot as plt
import huggingface_hub
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

SEED = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
hf_logging.set_verbosity_error(); hf_logging.disable_progress_bar()
huggingface_hub.utils.logging.set_verbosity_error()
print(f"torch {torch.__version__.split('+')[0]} | numpy {np.__version__} | running on CPU")

# %% A 30-line FSM logit mask on a toy prompt
VOCAB = ["{", '"answer"', ":", "true", "false", "}", "It", "Maybe"]
ID = {token: i for i, token in enumerate(VOCAB)}
# FSM for the schema {"answer": true|false}: state -> {allowed token: next state}
FSM = {0: {"{": 1}, 1: {'"answer"': 2}, 2: {":": 3}, 3: {"true": 4, "false": 4}, 4: {"}": 5}}

def toy_model(state: int) -> torch.Tensor:
    """Logits of a model that knows JSON syntax but, asked 'Is this transaction fraud?', wants to hedge."""
    if state == 3:  # right after {"answer": the model would rather write "It depends..." or "Maybe..."
        probs = {"It": 0.60, "Maybe": 0.30, "true": 0.06, "false": 0.04}
    else:           # everywhere else it confidently predicts the next piece of syntax
        probs = {next(iter(FSM[state])): 0.97}
    p = torch.full((len(VOCAB),), 1e-4)
    for token, v in probs.items():
        p[ID[token]] = v
    return (p / p.sum()).log()

def mask_logits(logits: torch.Tensor, state: int) -> torch.Tensor:
    """The whole trick: every token the FSM forbids in this state gets -inf before the softmax."""
    allowed = torch.tensor([ID[t] for t in FSM[state]])
    masked = torch.full_like(logits, float("-inf"))
    masked[allowed] = logits[allowed]
    return masked

def entropy_bits(p: torch.Tensor) -> float:
    p = p[p > 0]
    return max(0.0, float(-(p * p.log2()).sum()))  # max() avoids printing -0.00

state, output = 0, []
while state != 5:  # greedy constrained decoding
    logits = toy_model(state)
    p_raw, p_masked = logits.softmax(-1), mask_logits(logits, state).softmax(-1)
    token = VOCAB[int(p_masked.argmax())]
    print(f"state {state} | raw top {VOCAB[int(p_raw.argmax())]:>8} ({p_raw.max():.2f}) | "
          f"valid mass {p_raw[p_masked > 0].sum():.2f} | emit {token:>8} ({p_masked.max():.2f}) | "
          f"entropy {entropy_bits(p_raw):.2f} -> {entropy_bits(p_masked):.2f} bits")
    output.append(token)
    state = FSM[state][token]
print("\nJSON out:", "".join(output).replace(":", ": "))

# %% Simplex geometry of renormalisation
# Collapse the vocabulary to 3 outcomes: true, false, hedge (= everything the mask forbids).
CORNERS = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])  # true, false, hedge

def to_xy(p: np.ndarray) -> np.ndarray:
    """Barycentric (p_true, p_false, p_hedge) -> a 2D point inside the triangle."""
    return p @ CORNERS

def renormalise(p: np.ndarray) -> np.ndarray:
    """Mask 'hedge' and rescale. In 2D this slides p along the ray from the hedge corner onto the valid edge."""
    q = p.copy()
    q[2] = 0.0
    return q / q.sum()

dists = {"confident hedge": [0.06, 0.04, 0.90], "unsure model": [0.30, 0.20, 0.50],
         "genuine 60/40": [0.60, 0.40, 0.00], "hedge, leans false": [0.02, 0.08, 0.90]}
fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.add_patch(plt.Polygon(CORNERS, fill=False, lw=1.2, color="0.4"))
ax.plot(*CORNERS[:2].T, lw=6, alpha=0.3, color="tab:green", label="valid face (true-false edge)")
for (name, p), color in zip(dists.items(), ["tab:red", "tab:orange", "tab:blue", "tab:purple"]):
    p = np.array(p)
    q = renormalise(p)
    start, end = to_xy(p), to_xy(q)
    if not np.allclose(start, end):
        ax.annotate("", end, start, arrowprops=dict(arrowstyle="->", color=color, lw=1.6))
    ax.scatter(*start, color=color, s=55, zorder=3, label=name)
    print(f"{name:>18}: (true, false, hedge) = {p.tolist()} -> masked (true, false) = ({q[0]:.2f}, {q[1]:.2f})")
for xy, label, dy in zip(CORNERS, ["true", "false", "hedge (masked)"], [-0.07, -0.07, 0.03]):
    ax.text(xy[0], xy[1] + dy, label, ha="center", fontsize=11)
ax.set_title("Masking = sliding every distribution onto the valid edge\n(three different models land on the same 60/40 point)", pad=28)
ax.set_aspect("equal"); ax.set_axis_off(); ax.legend(loc="upper left", fontsize=8, frameon=False)
plt.show()

# %% Real model: how much mass does the mask throw away?
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"  # ~1 GB download on first run; CPU is fine
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
DIGIT_IDS = [tok.convert_tokens_to_ids(str(d)) for d in range(10)]  # Qwen tokenizes numbers digit by digit
rng = random.Random(SEED)

def make_problem() -> tuple[str, int]:
    """A four-operation word problem: multiply, subtract, multiply, add."""
    a, b, c, d, e = rng.randint(3, 9), rng.randint(12, 25), rng.randint(5, 30), rng.randint(2, 6), rng.randint(11, 19)
    q = (f"A baker makes {a} trays of {b} cookies. She sells {c} cookies, "
         f"then bakes {d} more trays of {e} cookies. How many cookies does she have now?")
    return q, a * b - c + d * e

PROBLEMS = [make_problem() for _ in range(20)]
ANSWER_FIRST = '{"answer": <integer>, "reasoning": <string>}'

def chat(user: str, schema: str | None) -> str:
    system = "You are a careful math assistant." + (f" Reply with JSON only, matching this schema: {schema}" if schema else "")
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def next_token_probs(text: str) -> torch.Tensor:
    return model(**tok(text, return_tensors="pt")).logits[0, -1].softmax(-1)

print("answer | free-form 1st token | P(digit) at token 1 | P(digit) after {\"answer\": | masked: top digit, P(correct 1st digit), entropy")
for q, ans in PROBLEMS[:5]:
    p_free = next_token_probs(chat(q, None))                        # no schema: what does it want to say first?
    p_json = next_token_probs(chat(q, ANSWER_FIRST) + '{"answer": ')  # schema-forced prefix, answer comes next
    masked = p_json[DIGIT_IDS] / p_json[DIGIT_IDS].sum()             # the mask + renormalise step
    top = int(p_free.argmax())
    print(f"{ans:>6} | {tok.decode([top])!r:>8} ({p_free[top]:.2f})     | {p_free[DIGIT_IDS].sum():>19.4f} | "
          f"{p_json[DIGIT_IDS].sum():>25.4f} | {int(masked.argmax())}, {masked.max():.2f}, "
          f"{masked[int(str(ans)[0])]:.2f}, {entropy_bits(masked):.2f} bits")

# %% Field order is computation order: answer-first vs reasoning-first JSON
CLOSE, BRIDGE = tok.convert_tokens_to_ids("}"), ', "answer": '  # syntax forced between the two fields
pieces = tok.batch_decode([[i] for i in range(tok.vocab_size)])
STRING_OK = torch.zeros(model.config.vocab_size, dtype=torch.bool)  # tokens legal inside a JSON string
STRING_OK[: tok.vocab_size] = torch.tensor([bool(s) and '"' not in s and "\\" not in s and s.isprintable() for s in pieces])
# Tokens that close the string and start the bridge. BPE merges them: '"', '",', ' "', ' ",'
# (a leading space just ends up inside the string, which is still valid JSON).
CLOSERS = {i: c[1:] for i, s in enumerate(pieces)
           if (c := s.removeprefix(" ")).startswith('"') and BRIDGE.startswith(c[1:])}
REASON_MASK = STRING_OK.clone(); REASON_MASK[list(CLOSERS)] = True    # write text, or close the string
DIGIT_MASK = torch.zeros_like(STRING_OK); DIGIT_MASK[DIGIT_IDS] = True
# After >= 1 digit the number may end: with a comma if another field follows it, with "}" if it is last.
COMMAS = [i for i, s in enumerate(pieces) if s.strip() == "," or s.lstrip() == ',"']
END_MASK = {True: DIGIT_MASK.clone(), False: DIGIT_MASK.clone()}      # keyed by answer_first
END_MASK[True][COMMAS] = True; END_MASK[False][CLOSE] = True

@torch.no_grad()
def json_generate(question: str, answer_first: bool, max_reason: int = 200) -> tuple[int, str]:
    """Greedy FSM-constrained decoding. Answer-first stops after the number: later fields can't change it."""
    schema = ANSWER_FIRST if answer_first else '{"reasoning": <string>, "answer": <integer>}'
    prefix = '{"answer": ' if answer_first else '{"reasoning": "'
    out = model(**tok(chat(question, schema) + prefix, return_tensors="pt"), use_cache=True)
    phase, forced, emitted, digits = ("number" if answer_first else "string"), [], [], ""
    while True:
        if forced:  # syntax the FSM dictates: no choice at all
            nxt = forced.pop(0)
        else:
            mask = REASON_MASK if phase == "string" else (END_MASK[answer_first] if digits else DIGIT_MASK)
            nxt = int(out.logits[0, -1].masked_fill(~mask, float("-inf")).argmax())
            if phase == "string" and (nxt in CLOSERS or len(emitted) >= max_reason):
                nxt = nxt if nxt in CLOSERS else tok.convert_tokens_to_ids('"')  # close the string ...
                forced = tok(BRIDGE[len(CLOSERS[nxt]):], add_special_tokens=False).input_ids  # ... force the rest
                phase = "number"
            elif phase == "number":
                if nxt not in DIGIT_IDS or len(digits) == 5:
                    break
                digits += str(DIGIT_IDS.index(nxt))
        emitted.append(nxt)
        out = model(input_ids=torch.tensor([[nxt]]), past_key_values=out.past_key_values, use_cache=True)
    return int(digits), prefix + tok.decode(emitted) + "}"

results = {}
for answer_first in (True, False):
    results[answer_first] = [json_generate(q, answer_first) for q, _ in PROBLEMS]
    n_correct = sum(pred == ans for (pred, _), (_, ans) in zip(results[answer_first], PROBLEMS))
    n_valid = sum(isinstance(json.loads(text), dict) for _, text in results[answer_first])
    print(f"{'answer-first' if answer_first else 'reasoning-first':>15}: {n_correct:>2}/{len(PROBLEMS)} correct, "
          f"{n_valid}/{len(PROBLEMS)} valid JSON")
print(f"\nProblem 1 (true answer {PROBLEMS[0][1]}): {PROBLEMS[0][0]}")
print("answer-first   ->", results[True][0][1])
print(textwrap.fill("reasoning-first -> " + results[False][0][1], width=110))

# %% Masking samples from the wrong distribution (exact enumeration)
# A 2-step toy LM with explicit probabilities. "A" is a trap prefix: likely, but rarely completable.
P1 = {"A": 0.7, "B": 0.3}
P2 = {"A": {"x": 0.1, "y": 0.9}, "B": {"x": 0.3, "y": 0.3, "z": 0.4}}
VALID = {("A", "x"), ("B", "x"), ("B", "y"), ("B", "z")}  # the grammar: after A only x is legal

seqs = [(a, b) for a in P1 for b in P2[a]]
p_model = {s: P1[s[0]] * P2[s[0]][s[1]] for s in seqs}
Z = sum(p_model[s] for s in VALID)
p_true = {s: p_model[s] / Z if s in VALID else 0.0 for s in seqs}  # what we want: P(y | y is valid)

def p_masked(s: tuple[str, str]) -> float:
    """What FSM masking samples: prod_t p(y_t | y_<t) / M_t, with M_t = valid next-token mass."""
    a, b = s
    m1 = sum(P1[t] for t in P1 if any((t, u) in VALID for u in P2[t]))  # step 1: both A and B can still finish
    m2 = sum(v for u, v in P2[a].items() if (a, u) in VALID)            # step 2: mass left after the mask
    return (P1[a] / m1) * (P2[a][b] / m2) if s in VALID else 0.0

print("seq | P_model | P(y | valid) | P_masked | masked / true")
for s in sorted(VALID):
    print(f"{' '.join(s):>3} | {p_model[s]:.3f}   | {p_true[s]:.3f}        | {p_masked(s):.3f}    | {p_masked(s) / p_true[s]:.2f}x")
tv = 0.5 * sum(abs(p_masked(s) - p_true[s]) for s in VALID)
print(f"total variation distance between masked decoding and the true conditional: {tv:.3f}")

# independent check: run the masked sampler itself, token by token, 100k times
gen = np.random.default_rng(SEED)
def masked_step(dist: dict[str, float], legal) -> str:
    """Drop illegal tokens, renormalise, sample one token."""
    toks = [t for t in dist if legal(t)]
    w = np.array([dist[t] for t in toks])
    return toks[gen.choice(len(toks), p=w / w.sum())]
draws = []
for _ in range(100_000):
    a = masked_step(P1, lambda t: any((t, u) in VALID for u in P2[t]))
    draws.append(f"{a} {masked_step(P2[a], lambda u: (a, u) in VALID)}")
print(f"Monte Carlo, token-by-token masked sampling: P(A x) = {draws.count('A x') / len(draws):.3f}")

# %% Tokenization side-note: forcing unnatural token boundaries
ctx = chat("Is 391 a prime number?", '{"answer": "yes" | "no"}') + '{"answer":'

@torch.no_grad()
def continuation_logprob(context: str, cont_ids: list[int]) -> float:
    """Sum of log p(token) over a forced continuation, one forward pass."""
    ids = tok(context, return_tensors="pt").input_ids
    logp = model(torch.cat([ids, torch.tensor([cont_ids])], dim=1)).logits[0, ids.shape[1] - 1 : -1].log_softmax(-1)
    return float(logp.gather(1, torch.tensor(cont_ids)[:, None]).sum())

for word in ("no", "yes"):
    text = f' "{word}"}}'
    paths = {
        "canonical BPE": tok(text, add_special_tokens=False).input_ids,
        "space forced alone": tok(" ", add_special_tokens=False).input_ids + tok(text[1:], add_special_tokens=False).input_ids,
        "one char per token": [tok(c, add_special_tokens=False).input_ids[0] for c in text],
    }
    base = continuation_logprob(ctx, paths["canonical BPE"])
    for name, ids in paths.items():
        lp = continuation_logprob(ctx, ids)
        ratio = "(reference)" if name == "canonical BPE" else f"{np.exp(base - lp):.0e}x less likely"
        print(f"{word:>3} | {name:>18} | {str([tok.decode([i]) for i in ids]):<38} | log p = {lp:7.2f} | {ratio}")
