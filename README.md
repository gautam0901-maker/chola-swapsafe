# chola-swapsafe

**You are about to switch something: a model, a package version, a runtime, a quantized model.
Is the new one really as good, or did it just look good on 50 examples?**

`swapsafe` compares an **old** and a **new** system case by case, on the *same* inputs, and gives one
statistically honest verdict. It works for:

| You are switching... | Example |
|---|---|
| an LLM or ML model | GPT model A → model B, a retired model → its replacement |
| a prompt or setting | prompt v3 → prompt v4 |
| a package **version** | onnxruntime 1.20 → 1.21, torch 2.9 → 2.10, transformers upgrade |
| a package / runtime | ONNX Runtime → ncnn, PyTorch → TensorRT |
| precision | FP32 → INT8 / FP16 / GGUF |

> Status: early development (v0.2.0.dev0). The API and CLI may change.

## Install

```bash
pip install git+https://github.com/gautam0901-maker/chola-swapsafe
```

## Two checks

| Command | You have | Question it answers |
|---|---|---|
| `swapsafe compare` | a **score** per case (pass/fail, accuracy, a quality score) | *Is the new system not worse than the old one by more than my margin?* |
| `swapsafe diff` | only the **outputs** per case (labels, text, numbers, logits). No correct answers needed | *Does the new system still give the same outputs?* |

Both pair the two runs by `case_id`, refuse to compare different test sets, and answer
**SAFE / WORSE / NOT ENOUGH DATA** (plus **BETTER** for `compare`). When the data is too small to
decide, they tell you how many cases you need.

Exit codes for CI: `0` safe/better, `1` worse/changed, `2` not enough data, `3` input error.

---

## `swapsafe diff`: did the outputs change?

Typical use: you upgrade a package or move to another runtime, and you want to know whether your model
still behaves the same. Run your inputs through both versions and save one output per case:

```jsonl
{"case_id": "img00001", "logits": [0.12, 2.31, -0.40], "target": 1}
```

```bash
swapsafe diff runtime_a.jsonl runtime_b.jsonl --max-change-rate 0.01 --mode argmax --margin 0.01
```

```text
Cases compared : 3000 (paired by case_id)
Same means     : same top-1 class (argmax)
Changed        : 8 of 3000 = 0.27%   95% CI [0.12%, 0.52%]
Number drift   : max |diff| 0.0161, per-case max |diff| median 0.00729, p99 0.0131
Limit          : at most 1.00% of outputs may change

VERDICT: SAFE - outputs are preserved
  With 95% confidence at most 0.52% of outputs change, below your 1.00% limit.

Changed cases (8):
  - img00223: class 1 -> class 3   max |diff| 0.00556
  - img00451: class 0 -> class 3   max |diff| 0.0076
  ...

Accuracy against targets (paired):
  Old / New      : 72.7% / 72.8%   change +0.1 pts [-0.1 pts, +0.2 pts]
  VERDICT        : SAFE TO SWITCH
```

Note what this shows: **accuracy is the same, but 8 inputs now get a different answer.** An accuracy
number alone would never show you that. (`examples/runtime_a.jsonl` / `runtime_b.jsonl` are
synthetic data, so you can try this yourself.)

What counts as "the same output" (`--mode`):

| Mode | For | Same when |
|---|---|---|
| `exact` | labels, class ids, text, JSON values | equal (`--normalize-text` ignores whitespace) |
| `numeric` | numbers, vectors, embeddings | equal within `--rtol` / `--atol` (like `numpy.allclose`) |
| `argmax` | logits / probabilities of a classifier | same top-1 class (number drift is still reported) |
| `auto` (default) | | `numeric` if all outputs are numbers, else `exact` |

The share of changed cases gets an **exact (Clopper-Pearson) interval**, which never gives an
interval narrower than it should be. If both files contain a `target`, add `--margin` to also check
accuracy with the paired engine below.

How many inputs do you need to show that at most 1% of outputs change?

```bash
swapsafe plan --max-change-rate 0.01      # -> about 368 cases (if none change)
```

---

## `swapsafe compare`: is the new system at least as good?

Each file has one score per test case (and optionally per repeated run):

```jsonl
{"case_id": "q001", "passed": true}
{"case_id": "q002", "passed": false}
```

```bash
swapsafe compare old.jsonl new.jsonl --margin 0.02
```

```text
Cases compared : 400 (paired by case_id)
Metric         : pass rate (pass/fail, 1 run per case)
Old / New      : 90.0% / 94.2%
Change         : +4.2 pts   95% CI [+1.9 pts, +6.9 pts]   (positive = new is better)
Changed cases  : 23 (new fixed 20, new broke 3)   exact McNemar p = 0.000488
Margin         : new may be at most 2.0 pts worse

VERDICT: SAFE TO SWITCH - the new system is better
  With 95% confidence the new system is better (lower bound +1.9 pts).

Cases where the new system is worse (3):
  - q007  (passed before, fails now)
  ...
```

The same two systems on only the first 40 cases:

```text
Change         : +2.5 pts   95% CI [-9.0 pts, +14.6 pts]
VERDICT: NOT ENOUGH DATA - cannot decide yet
  ... If the systems are really equal, about 1472 cases would be needed to decide.
```

```bash
swapsafe plan --margin 0.03 --discordance 0.10   # how many test cases do I need?
```

## Why not just compare two percentages?

* **Small test sets lie.** At 50 cases, an 80% pass rate has a 95% interval of roughly 67–89%.
* **The cases must be paired.** The same case answered by both systems carries most of the
  information. swapsafe matches cases by `case_id` and refuses to compare different test sets
  (a missing case is often exactly the one where the new system crashed).
* **"No significant difference" is not "safe".** swapsafe asks the real question:
  *"is the new system not worse by more than X?"* (a non-inferiority test).
* **Same accuracy does not mean same behaviour.** `swapsafe diff` shows which inputs changed.

**Choose the margin / limit before you look at the results.** Changing it afterwards defeats the purpose.

## Methods

* `compare`, pass/fail, 1 run per case: Newcombe (1998) hybrid score interval for the paired
  difference + exact McNemar test.
* `compare`, continuous scores or repeated runs: runs are averaged per case (the case is the unit,
  so repeats don't fake sample size); interval = the wider of a BCa bootstrap and a t-interval;
  Wilcoxon signed-rank as a cross-check.
* `diff`: exact Clopper-Pearson interval on the share of changed cases.
* Verdicts compare the two-sided 95% interval with the margin / limit.

### Validation

`scripts/coverage_sim.py` checks by simulation how often the "95%" intervals really contain the
true difference (full output: `docs/validation_output.txt`):

| Cases | swapsafe pass/fail (Newcombe) | naive Wald interval | swapsafe continuous |
|---|---|---|---|
| 20 | 96.0% – 100% | **76.0%** – 99.9% | 95.2% |
| 50 | 95.0% – 99.7% | 91.7% – 98.6% | 95.8% |
| 100 | 95.4% – 98.5% | 93.5% – 95.9% | 94.9% |
| 200 | 95.0% – 97.6% | 94.6% – 95.1% | 95.9% |

The naive interval used in many eval scripts is far too narrow for small test sets, so it would call
a model "safe" too often. swapsafe's intervals stay at or above 95% in these tests (the continuous
column uses 1,000 simulations, so ±0.7% is simulation noise). The tests also check the `diff`
interval's coverage and compare all intervals with statsmodels.

## Roadmap

- [x] v0.1: `compare` (paired non-inferiority), `plan`
- [x] v0.2: `diff` (output agreement: exact / numeric / argmax), accuracy against targets
- [ ] v0.3: `swapsafe run`: run your script under two package versions in isolated environments
      (`--old "onnxruntime==1.20" --new "onnxruntime==1.21"`), then compare automatically
- [ ] GitHub Action + PR comment (e.g. on Dependabot/Renovate upgrades), pytest plugin
- [ ] Importers: promptfoo, DeepEval, Inspect AI, lm-eval-harness
- [ ] Per-slice report
- [ ] `swapsafe scan`: find model IDs in your repo that have announced retirement dates

## License

MIT, by Gautam Ramesh.
