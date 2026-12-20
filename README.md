# chola-swapsafe

**You are about to switch something: a model, a package version, a runtime, a quantized model.
Is the new one really as good, and what exactly changed?**

`swapsafe` runs or reads the **old** and the **new** version on the *same* inputs, compares them case
by case, and tells you, with honest statistics:

* **is it safe to switch?** SAFE / BETTER / WORSE / NOT ENOUGH DATA
* **what changed?** values, types, new or removed fields, longer or shorter lists, new crashes,
  warnings, speed

| You are switching... | Example |
|---|---|
| a package **version** | pandas 2.2 → 3.1, onnxruntime 1.20 → 1.21, torch, transformers |
| a package / runtime | ONNX Runtime → ncnn, PyTorch → TensorRT |
| precision | FP32 → INT8 / FP16 / GGUF |
| an LLM or ML model, a prompt | a retired model → its replacement |
| your own function or tool | old implementation → refactored one |

> Status: early development (v0.2.1.dev0). The API and CLI may change.

```bash
pip install git+https://github.com/gautam0901-maker/chola-swapsafe
```

---

## Example: what does upgrading pandas 2.2 → 3.1 change in my code?

swapsafe doesn't need to know *what* you are testing. Everything is a function from **input → output**.
You write (or generate) a small test script with two functions:

```python
def cases():      # the inputs, the same for old and new
    return {"string_column": ..., "groupby_mean": ..., ...}

def run(x):       # call the thing you test and return its output
    return ...
```

Record it once in each environment, then compare:

```bash
# environment with pandas 2.2.3
swapsafe record examples/pandas_upgrade/harness.py -o pandas_old.jsonl
# environment with pandas 3.1.2
swapsafe record examples/pandas_upgrade/harness.py -o pandas_new.jsonl

swapsafe diff pandas_old.jsonl pandas_new.jsonl --max-change-rate 0.05
```

Real output (the recorded files are in `examples/pandas_upgrade/`, so you can run the diff yourself):

```text
Cases compared : 24 (paired by case_id)
Changed        : 12 of 24 = 50.00%   95% CI [29.12%, 70.88%]
Crashes        : 2 NEW, 0 fixed, 0 in both versions

VERDICT: CHANGED - too many outputs differ

What changed (cases affected, by field):
  dtype            6 cases ( 25.00%)  changed, e.g. 'object' -> 'str'
  dtypes.city      2 cases (  8.33%)  changed, e.g. 'object' -> 'str'
  index            1 cases (  4.17%)  list shorter in 1 case(s), mean change -1.00 items
  values[*]        1 cases (  4.17%)  values changed (1 of 56 values = 1.79%), max |diff| 99

New crashes (old version worked):
     1 x ValueError: Invalid frequency: H. ...
     1 x ValueError: Invalid frequency: M. ...

Warnings recorded (cases in old / new):
     1 / 0    FutureWarning: ChainedAssignmentError: behaviour will change in pandas 3.0!
     1 / 0    FutureWarning: 'H' is deprecated and will be removed in a future version ...
  -> 4 of the 12 changed cases already raised a warning in the OLD version.

Changed cases (12):
  - date_range_hourly: NEW CRASH ValueError: Invalid frequency: H. ...
  - chained_assignment: values[0]: 100 -> 1
  - groupby_categorical: index: length 4 -> 3 (+1 more)
  ...
```

Every line is a real pandas 3 change: removed frequency aliases (crash), the new `str` dtype, empty
categories dropped by `groupby`, and **chained assignment silently no longer writing the value**
(100 → 1). That last one doesn't crash, it just gives a different number.

### Example: OpenCV 4.14 → 5.1 (or your own build vs the official wheel)

`examples/opencv_upgrade/harness.py` runs 36 everyday OpenCV operations (resize, colour conversion,
blur, Canny, warps, contours, kmeans, ORB, ...) on 8 seeded synthetic images. On Linux x86-64,
opencv-python-headless 4.14.0.94 → 5.1.0.95:

```text
$ swapsafe diff cv_4.14.jsonl cv_5.1.jsonl --max-change-rate 0.05 --atol 0
Changed        : 16 of 288 = 5.56%   95% CI [3.21%, 8.87%]

Changed by group (case id before '/'):
  warp_affine                 8 of 8    cases changed
  warp_perspective            8 of 8    cases changed
  unchanged (34 groups): adaptive_threshold, bilateral, box_filter, canny, clahe, ...
```

Everything else is bit-identical; only the two warp functions moved pixels (by up to 4 grey levels).
Recording the **same** environment twice is a quick determinism check: it must report
`(all outputs identical)`. The harness also saves OpenCV's build information (`info()`) in the
`.meta.json` file, so you can see which build produced which result.

### Let swapsafe write the test script

```bash
swapsafe init model.onnx              # ONNX model    -> runs it with onnxruntime
swapsafe init numpy.linalg:norm       # Python function -> imports and calls it
swapsafe init "mytool --in {input}"   # command line  -> compares exit code + output
```

swapsafe recognises the kind of target and writes `harness.py`, which works immediately with example
inputs. **Replace `cases()` with your real inputs** for a meaningful test. Random inputs check the
numerics, not real behaviour.

`record` saves the output, any crash (exception type and message), warnings, and timing for every
case, plus the Python and package versions (`PACKAGES = [...]` in the harness) in `*.meta.json`.

---

## The commands

| Command | You have | Question |
|---|---|---|
| `swapsafe diff` | the **outputs** of old and new (no correct answers needed) | Does the new version still give the same outputs? What changed? |
| `swapsafe compare` | a **score** per case (pass/fail, accuracy, recall, errors, latency) | Is the new version not worse than the old one by more than my margin? |
| `swapsafe check` | several of the above in a TOML file | Is it safe on **all** of them? |
| `swapsafe record` / `init` | a test script / a target | (produce the files above) |
| `swapsafe plan` | | How many test cases do I need? |

Exit codes for CI: `0` safe/better, `1` worse/changed, `2` not enough data, `3` input error.

### `swapsafe diff`: did the outputs change?

```bash
swapsafe diff old.jsonl new.jsonl --max-change-rate 0.01 [--mode ...] [--max-slowdown 1.2] [--margin 0.01]
```

| `--mode` | For | Same when |
|---|---|---|
| `structured` | dicts, lists, arrays (anything `record` saves) | every field equal; numbers within `--rtol`/`--atol` |
| `exact` | labels, class ids, text | equal (`--normalize-text` ignores whitespace) |
| `numeric` | numbers, vectors, embeddings | within `--rtol` / `--atol` |
| `argmax` | classifier logits / probabilities | same top-1 class (number drift still reported) |
| `auto` (default) | | structured for dicts, numeric for numbers, else exact |

* A **new crash** (the old version worked) always counts as a change and is listed first.
* `--max-slowdown 1.2` also fails the check if the new version is more than 20% slower
  (paired geometric-mean time ratio with a 95% interval).
* If both files contain a `target`, `--margin` also checks accuracy.

Example with synthetic classifier outputs (`examples/runtime_a.jsonl`, `runtime_b.jsonl`): accuracy is
the same (72.7% vs 72.8%), but **8 of 3000 images get a different answer**. An accuracy number alone
would never show that.

### `swapsafe compare`: is it at least as good?

```bash
swapsafe compare old.jsonl new.jsonl --margin 0.02
```

```text
Old / New      : 90.0% / 94.2%
Change         : +4.25 pts   95% CI [+1.92 pts, +6.88 pts]   (positive = new is better)
Changed cases  : 23 (new fixed 20, new broke 3)   exact McNemar p = 0.000488
VERDICT: SAFE TO SWITCH - the new system is better
```

* Several values per case (repeated runs, or objects in an image) are allowed (`run` field).
  `--aggregate pooled` computes the rate over **all** items (e.g. detection recall = found objects /
  all objects) and still treats each case as one unit for the uncertainty, because objects in one
  image are not independent.
* `--lower-is-better` for false positives, error rates or latency (shown in plain units, e.g.
  `1.53 → 2.42 false positives per image`).
* With too few cases you get **NOT ENOUGH DATA** and the number of cases you would need. If the
  new version is clearly worse but it is unclear by how much, the report says exactly that.

### `swapsafe check`: several metrics, one decision

Real switches need more than one number. A quantized detector may find *more* objects but also raise
*more* false alarms. `examples/detection/swapsafe.toml` (synthetic data):

```toml
[vars]
variant = "int8"            # override with --var variant=fp32

[[check]]
name = "recall, all objects"
old = "recall_fp32.jsonl"
new = "recall_{variant}.jsonl"
margin = 0.01
aggregate = "pooled"

[[check]]
name = "false positives per image"
old = "fp_fp32.jsonl"
new = "fp_{variant}.jsonl"
margin = 0.25
lower_is_better = true

[[check]]
name = "same detections per image"
type = "diff"
old = "out_fp32.jsonl"
new = "out_{variant}.jsonl"
max_change_rate = 0.05
mode = "exact"
```

```text
$ swapsafe check examples/detection/swapsafe.toml
  [PASS] recall, all objects        BETTER   change +1.81 pts [+1.47 pts, +2.15 pts], margin 1.00 pts
  [FAIL] false positives per image  WORSE    new - old +0.8933 [+0.8451, +0.9427], may rise at most 0.25
  [FAIL] same detections per image  WORSE    285/1500 changed = 19.00% [17.04%, 21.08%], limit 5.00%

OVERALL: DO NOT SWITCH - at least one check failed
```

The switch is SAFE only if **every** check passes, each at the 95% level (an intersection-union
test), so no multiple-testing correction is needed. **Choose margins and limits before looking at the
results**, and commit the file.

---

## Why not just compare two numbers?

* **Small test sets lie.** At 50 cases, an 80% pass rate has a 95% interval of roughly 67–89%.
* **Cases must be paired.** swapsafe matches cases by `case_id` and refuses to compare different test
  sets (a missing case is often exactly the one where the new version crashed).
* **"No significant difference" is not "safe".** swapsafe asks: *is the new version not worse by more
  than X?* (non-inferiority).
* **Same accuracy is not the same behaviour.** `diff` shows which inputs changed, and how.
* **One metric hides trade-offs.** `check` looks at all of them.

## Methods

* `compare`, pass/fail, 1 run per case: Newcombe (1998) hybrid score interval for the paired
  difference + exact McNemar test.
* `compare`, scores or repeated runs: per-case averages; interval = the wider of a BCa bootstrap and
  a t-interval; Wilcoxon signed-rank as a cross-check.
* `compare --aggregate pooled`: ratio of sums with cases as clusters; interval = the wider of a paired
  cluster bootstrap and a delta-method t-interval.
* `diff`: exact Clopper-Pearson interval on the share of changed cases; speed: t-interval on
  log(new/old) per case.
* Verdicts compare the two-sided 95% interval with the margin / limit.

### Validation

`scripts/coverage_sim.py` checks by simulation how often the "95%" intervals really contain the true
difference (full output: `docs/validation_output.txt`):

| Cases | swapsafe pass/fail (Newcombe) | naive Wald interval | swapsafe continuous |
|---|---|---|---|
| 20 | 96.0% – 100% | **76.0%** – 99.9% | 95.2% |
| 50 | 95.0% – 99.7% | 91.7% – 98.6% | 95.8% |
| 100 | 95.4% – 98.5% | 93.5% – 95.9% | 94.9% |
| 200 | 95.0% – 97.6% | 94.6% – 95.1% | 95.9% |

The naive interval used in many eval scripts is far too narrow for small test sets, so it would call a
model "safe" too often. The tests also check the `diff` and pooled intervals' coverage and compare
the intervals with statsmodels. Pooled mode was cross-checked against an independent
cluster-bootstrap analysis of a real object-detection evaluation (several thousand images): identical
point estimates, interval limits within 0.0003.

## Roadmap

- [x] v0.1: `compare` (paired non-inferiority), `plan`
- [x] v0.2: `diff` (output agreement), accuracy against targets
- [x] v0.2.1: `record`, `init`, structured "what changed" diff, crashes, warnings, speed,
      `--aggregate pooled`, `check` (several metrics)
- [ ] v0.3: `swapsafe run`: create the old/new environments automatically
      (`--old "onnxruntime==1.20" --new "onnxruntime==1.21"`) and compare in one command
- [ ] Detection-aware diff (match boxes by IoU), GitHub Action + PR comment, pytest plugin
- [ ] Importers: promptfoo, DeepEval, Inspect AI, lm-eval-harness

## License

MIT, by Gautam Ramesh.
