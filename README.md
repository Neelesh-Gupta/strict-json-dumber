# Does forcing an AI model to write JSON make it worse at maths?

Programs often ask a language model (an AI that writes text) to reply in JSON, a strict data format. A filter makes sure the reply is always valid: it blocks every next word that would break the format. This experiment shows what that filter can cost. A small model solved 20 word problems twice. When the JSON asked for the answer first, it got 0 right. When the JSON asked for the reasoning first, it got all 20 right.

## What the code does

1. Builds the filter from scratch, in about 30 lines, on a made-up 8-word vocabulary.
2. Draws what the filter does to the model's beliefs.
3. Measures how a real model reacts when it must answer straight away.
4. Compares answer-first and reasoning-first JSON on 20 word problems.
5. Shows two more side effects: the filter can favour the wrong full reply, and it can force odd spellings of the same text.

## Blog post

[Why Forcing an LLM to Output Valid JSON Can Secretly Make It Dumber](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/strict-json-dumber/)

## Words used here

| Word | Meaning |
|---|---|
| Token | A piece of text the model reads or writes: a word, part of a word, a digit or a symbol |
| Mask | The filter. It gives blocked tokens zero chance |
| FSM (finite state machine) | A small rulebook that knows where we are in the JSON and which tokens may come next |
| Renormalise | Scale the chances that are left so they add up to 1 again |
| Valid mass | The total chance the model gave to allowed tokens before the filter |
| Hedge | Avoid a clear answer, as in "It depends" |
| Entropy | How unsure the model is, in bits. 0 means certain |
| Greedy decoding | Always pick the most likely allowed token |
| BPE | The method that cuts text into tokens |
| Qwen2.5-0.5B-Instruct | The small open model used here, with about half a billion parameters |

## How it works

![Loop diagram: the model scores tokens, the constraint engine blocks invalid ones, and the decode step picks a token and repeats](results/json_logit_mask_pipeline.png)

*Illustration, not measured data. Start in the middle. The model (green and purple) scores every possible next token. The constraint engine (red) blocks tokens that would break the JSON, and the chance they had (orange box) is thrown away. The decode step (left) scales up what is left, picks a token and goes round again.*

## What each part of the code does

### Part 1: Setup

Installs fixed versions of the libraries and sets the random seed.

### Part 2: The filter on a toy model

A made-up model is asked if a transaction is fraud. It wants to hedge, but the JSON only allows `true` or `false`.

**Result:** the model gave `true` only 0.06 and hedging 0.90. After the filter, `true` shows 0.60. The output is `{"answer": true}`, with no sign of the doubt.

### Part 3: A picture of the filter

Draws four made-up models as points in a triangle, before and after the filter.

![Triangle with four starting points and arrows to the bottom edge, where three of them land on the same point](results/four_models_projected_onto_valid_edge.png)

*Computed from four made-up models. Each corner is one choice: true, false or hedge. A point near a corner means a strong belief in that choice. Arrows show where the filter moves each model. Red, orange and blue start far apart but share one end point on the green edge. Only purple lands elsewhere.*

![Animation of a red dot sliding from the hedge corner to the true-false edge, then a blue dot appearing at the same spot](results/simplex-projection.gif)

*Illustration of the same idea. The red dot is a model that mostly hedges. The filter slides it down the dashed line to the green edge. The blue dot is a model that truly believed 60/40. After the filter, the two look the same.*

**Result:** three different models all come out as 0.60 true and 0.40 false. The fourth comes out as 0.20 and 0.80.

### Part 4: A real model that must answer at once

Looks at the first token the real model wants to write, on 5 of the problems.

**Result:** with no JSON rules, its top first token is `To`, as in "To find the total". It gives digits a chance of only 0.0015 to 0.0022. Once `{"answer": ` is already written, digits get 0.9989 to 0.9998. So the model accepts the format, but it has not done the working yet.

### Part 5: Answer first or reasoning first

Runs 20 word problems twice with the filter on. The two fields are the same; only their order changes.

![Two columns comparing answer-first and reasoning-first JSON, read from top to bottom](results/json_answer_first_vs_reasoning_first.png)

*Drawing based on problem 1. Read each column downwards. The blue bracket marks what the model can look back at when it answers. On the left that is almost nothing. On the right it is the full working. The right column has 121 reasoning tokens, as counted by the check below. The bottom line says "same prompt", but the JSON rules in the prompt also change order.*

| Order | Correct | Valid JSON |
|---|---|---|
| Answer first | 0/20 | 20/20 |
| Reasoning first | 20/20 | 20/20 |

**Result:** putting the reasoning first changed the score from 0/20 to 20/20.

**Extra check:** in the main code a comma ends the answer-first number, because another field follows. An earlier version of the code let only `}` end it. `checks/check_number_ending_and_reasoning_length.py` puts that old rule back and compares the two. The score is 0/20 both ways. Under the old rule 19 of the 20 wrong numbers hit the 5-digit limit (problem 1 became 12355). With the comma allowed none do (problem 1 is 123). The check also counts the reasoning tokens: 121 for problem 1, and 87 to 126 across all 20.

### Part 6: The filter can favour the wrong reply

Uses a tiny made-up model that writes two letters. Starting with A is likely, but A almost always leads to a reply that is not allowed.

![Animation of a two-step tree that shifts between what the filter produces and the correct odds](results/local-vs-global-tree.gif)

*Illustration using the exact numbers from this part. Yellow is the A path and teal is the B path. The red dotted line is not allowed. The first two lines get thicker or thinner with their chance; the later lines keep their width. The numbers on the right move between what the filter gives (A x at 0.70) and the correct odds (A x at 0.19).*

| Reply | Correct odds | Odds with the filter |
|---|---|---|
| A x | 0.189 | 0.700 |
| B x | 0.243 | 0.090 |
| B y | 0.243 | 0.090 |
| B z | 0.324 | 0.120 |

**Result:** the filter picks A x 3.70 times too often. Running the filter 100,000 times gives 0.702, which agrees with the formula.

### Part 7: Same text, different pieces

Scores the same text cut into tokens in three ways.

**Result:** for `"no"`, the normal cut has a log chance of -1.55. Forcing the space to be its own token drops it to -45.08. One character per token drops it to -86.29. A lower number means the model finds it far less likely.

## Limits

- One small model, one kind of word problem, 20 problems, one run with no randomness. It shows a direction, not how big the effect is elsewhere.
- The wording of the JSON rules in the prompt also changes order with the fields, as it must.
- The answer-first run stops after the number, so its output has no reasoning field. Nothing written later could change the answer.
- The filter makes nearly every output valid by design, so 20/20 valid JSON is expected.
- Parts 2, 3 and 6 use made-up models to show the idea.
- The rule for ending a number affects which wrong numbers appear. The extra check tried two rules, and the score was 0/20 with both.

## Files

| Path | What it is |
|---|---|
| `strict_json_dumber.py` | All the code, split into 7 parts |
| `strict_json_dumber.ipynb` | The same code as a notebook, with its outputs |
| `checks/check_number_ending_and_reasoning_length.py` | Extra check of part 5 |
| `results/strict_json_dumber_outputs.txt` | Printed output of each part |
| `results/number_ending_and_reasoning_length_outputs.txt` | Printed output of the extra check |
| `results/` | All images and animations |
| `animations/` | Code and source files for the animations and drawings |
| `requirements.txt` | Library versions |

## Run it

Use Python 3.11. No graphics card is needed.

```bash
pip install -r requirements.txt
jupyter notebook strict_json_dumber.ipynb
python checks/check_number_ending_and_reasoning_length.py
```

The first run downloads the model (about 1 GB). After that the notebook took about 4 minutes in one run and about 12 in another, on the same laptop. The `.py` file is the same code with cell markers; open it in VS Code to run it part by part. It will not run with plain `python`, because its first part uses a notebook install command.
