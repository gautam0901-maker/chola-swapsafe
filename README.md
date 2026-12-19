# chola-swapsafe

**Your model is being retired. Is the replacement really as good, or did it just look good on 50 examples?**

`swapsafe` compares the per-case results of your **current** system and a **candidate**
(a new model, a new prompt, a quantized model) on the *same* test cases and gives one
statistically honest verdict:

| Verdict | Meaning |
|---|---|
| ✅ **SAFE** | With 95% confidence the new system is at most *margin* worse |
| ✅ **BETTER** | With 95% confidence the new system is better |
| ❌ **WORSE** | With 95% confidence it is worse by more than *margin* |
| ⚠️ **NOT_ENOUGH_DATA** | Your test set is too small to decide, and swapsafe tells you how many cases you need |

> Status: early development (v0.1.0.dev0). The API and CLI may change.

## Install

```bash
pip install git+https://github.com/gautam0901-maker/chola-swapsafe
```

## Use

Each file has one row per test case (and optionally per repeated run):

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
  - q113  (passed before, fails now)
  - q256  (passed before, fails now)
```

The same two systems on only the first 40 cases:

```text
Change         : +2.5 pts   95% CI [-9.0 pts, +14.6 pts]
VERDICT: NOT ENOUGH DATA - cannot decide yet
  ... If the systems are really equal, about 1472 cases would be needed to decide.
```

Try it yourself with the files in `examples/`.

Exit codes for CI: `0` safe/better, `1` worse, `2` not enough data, `3` input error.

How many test cases do you need?

```bash
swapsafe plan --margin 0.03 --discordance 0.10
```

## Why not just compare two percentages?

* **Small test sets lie.** At 50 cases, an 80% pass rate has a 95% interval of roughly 67-89%.
* **The cases must be paired.** The same case answered by both systems carries most of the
  information. swapsafe matches cases by `case_id` and refuses to compare different test sets.
* **"No significant difference" is not "safe".** swapsafe asks the real question,
  *"is the new system not worse by more than X?"* (a non-inferiority test).

## Methods

* Pass/fail, 1 run per case: Newcombe (1998) hybrid score interval for the paired
  difference + exact McNemar test.
* Continuous scores or repeated runs: runs are averaged per case (the case is the unit,
  so repeats don't fake sample size); interval = the wider of a BCa bootstrap and a
  t-interval; Wilcoxon signed-rank as a cross-check.
* Verdict: compare the two-sided 95% CI of (new - old) with `-margin`.

### Validation

`scripts/coverage_sim.py` checks by simulation how often the "95%" intervals really
contain the true difference (full output: `docs/validation_output.txt`):

| Cases | swapsafe pass/fail (Newcombe) | naive Wald interval | swapsafe continuous |
|---|---|---|---|
| 20 | 96.0% – 100% | **76.0%** – 99.9% | 95.2% |
| 50 | 95.0% – 99.7% | 91.7% – 98.6% | 95.8% |
| 100 | 95.4% – 98.5% | 93.5% – 95.9% | 94.9% |
| 200 | 95.0% – 97.6% | 94.6% – 95.1% | 95.9% |

The naive interval used in many eval scripts is far too narrow for small test sets, so it
would call a model "safe" too often. swapsafe's intervals stay at or above 95% in these tests
(the continuous column uses 1,000 simulations, so ±0.7% is simulation noise).

**Choose the margin before you look at the results.** Changing it afterwards defeats the purpose.

## Roadmap

- [ ] Importers: promptfoo, DeepEval, Inspect AI, lm-eval-harness
- [ ] GitHub Action + PR comment, pytest plugin
- [ ] Per-slice report
- [ ] `swapsafe scan`: find model IDs in your repo that have announced retirement dates
- [ ] Quantization mode: FP32 vs INT8/GGUF prediction flip rate

## License

MIT, by Gautam Ramesh.
