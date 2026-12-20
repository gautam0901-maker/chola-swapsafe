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

Real output, the top of the report (the recorded files are in `examples/pandas_upgrade/`, so you
can run the diff yourself):

```text
REVIEW SUMMARY
What was switched:
  pandas                   2.2.3 -> 3.1.2   [MAJOR update]
                           release notes: https://pypi.org/project/pandas/3.1.2/

VERDICT: CHANGED - too many outputs differ - 12 of 24 outputs changed (50.00%, 95% CI [29.12%, 70.88%])

Findings (most important first):
  [BREAKING ] NEW CRASH ValueError: Invalid frequency: H. ...  (1 case)
              cases: date_range_hourly
              - the OLD version warned: FutureWarning: 'H' is deprecated and will be removed ...
  [BREAKING ] index: structure changed (length), e.g. index: length 4 -> 3  (1 case)
              cases: groupby_categorical
              - the OLD version warned: FutureWarning: The default of observed=False is deprecated ...
  [BEHAVIOUR] values[*]: results changed (max |diff| 99 = 99.0% of the value range)  (1 case)
              cases: chained_assignment
              - the OLD version warned: FutureWarning: ChainedAssignmentError: behaviour will change ...
              - LARGE difference (more than 25% of the value range): check correctness, not rounding
  [TYPE     ] dtype: data type changed, e.g. dtype: 'object' -> 'str'  (6 cases)
              - code that checks or depends on the type may behave differently ...

Next steps:
  1. Fix or consciously accept the 3 BREAKING case(s) first; ...
  2. Read the release notes for pandas 2.2.3 -> 3.1.2 (MAJOR update): https://...
  3. Inspect an example of the top finding: swapsafe show ... --case date_range_hourly
  4. Rule out noise: record the OLD version a second time and add --baseline <file>; ...
```

Every finding is a real pandas 3 change: removed frequency aliases (crash), empty categories dropped
by `groupby`, the new `str` dtype, and **chained assignment silently no longer writing the value**
(100 → 1), which gives a different number without any error. The old version had warned about 4 of
the 12 changes, and the report shows that next to each finding.

## What the report gives a reviewer

Large, noisy diffs get skimmed and accepted without being read. swapsafe's report is designed for a
reviewer who has to make a decision:

| A reviewer asks... | swapsafe shows |
|---|---|
| What exactly was switched? | package versions with **MAJOR / minor / patch**, release-notes link, Python, platform, build info, and a warning if the test script itself changed |
| Is it safe? | one verdict with a confidence interval, against a limit you chose beforehand |
| What changed, most important first? | **findings by severity**: BREAKING (crash, missing field, structure) → BEHAVIOUR → TYPE → PRECISION (rounding) → ADDED → FIXED → NOISE |
| Why might it have changed? | hints: *the old version warned about this*, *all inputs affected → systematic*, *only some → depends on the data*, *difference is 1.6% of the range → rounding*, *non-deterministic* |
| Is it real or just noise? | `--baseline old_again.jsonl`: cases that change even between two runs of the OLD version are marked NOISE and left out of the verdict |
| What does the output difference look like, and why? | each finding first states the **output difference** (share of values, size, direction), then the **likely cause** with its evidence (see below) |
| Can I see it myself? | `swapsafe show OLD NEW --case ID`: **0. the raw outputs side by side** (JSON with changed lines marked, or the raw array values around the largest difference) → **1. output difference → 2. what changed (likely cause + evidence) → 3. what to do**, then details. `--save DIR` writes the complete OLD and NEW outputs (JSON; PNG + amplified difference image for images) to open in your own tools |
| Can I trust the summary? | every finding carries a **raw** line with the actual old and new values of one case |
| What do I do now? | **next steps**: what to fix first, which release notes to read, which case to inspect, which `--atol` would accept rounding |

The text report is plain ASCII (safe on every terminal); `--format markdown` gives the same review as
a pull-request comment, `--format json` for tools.

### Example: OpenCV 4.14 → 5.1 on Windows ARM64, with a noise baseline

`examples/opencv_upgrade/harness.py` runs 36 everyday OpenCV operations (resize, colour conversion,
blur, Canny, warps, contours, kmeans, ORB, ...) on 8 seeded synthetic images. Recorded on a Windows 11
ARM64 laptop: a self-built opencv-python 4.14.0 wheel (twice) and the official 5.1.0.95 wheel.

```text
$ swapsafe diff cv_4.14.jsonl cv_5.1.jsonl --max-change-rate 0.05 --atol 0 --baseline cv_4.14_again.jsonl
What was switched:
  opencv-python            4.14.0+031876b -> 5.1.0.95   [MAJOR update]
  note: info 'build' differs: old: C++ Compiler: ...VS 2022/BuildTools/MSVC/14.44...; new: ...MSVC/14.52...

Findings (most important first):
  [PRECISION] warp_affine: small number differences (max |diff| 4 = 1.6% of the value range)  (8 of 8 cases)
              output: 12.0% of values differ (all 8 cases together); largest 4 = 1.6% of the value range; 88% are 1 level; no direction
              likely cause: same algorithm, slightly different arithmetic (8 of 8 cases)
              - all 8 inputs of 'warp_affine' are affected -> systematic change (implementation, ...)
              - rounding-size difference; to accept it rerun with --atol 4
  [PRECISION] warp_perspective: small number differences (max |diff| 4 = 1.6% of the value range)  (8 of 8 cases)
  [NOISE    ] kmeans: output changes even between two runs of the OLD version  (3 of 8 cases)
  [NOISE    ] clahe: output changes even between two runs of the OLD version  (2 of 8 cases)
              - non-deterministic: fix seeds / threads before trusting comparisons of these cases
```

Without the baseline, CLAHE and kmeans would look like effects of the upgrade. In fact the self-built
4.14 wheel was **non-deterministic with multiple threads** (CLAHE differed by up to 248 grey levels
between identical calls), a Windows ARM64 threading problem that OpenCV fixed upstream
(opencv/opencv#30602, fixed by #29833/#29835). The official 5.1 wheel is deterministic. Everything else
is bit-identical; only the two warp functions moved pixels, by up to 4 grey levels:

```text
$ swapsafe show cv_4.14.jsonl cv_5.1.jsonl --case warp_affine/synthetic0 --atol 0
Output: 64x64x3 uint8 image in both versions

0. THE OUTPUTS (raw, side by side - see the difference yourself)
  raw values around the largest difference (rows 6..10, cols 51..57, channel 0):
    OLD                            NEW                            NEW - OLD  ('.' = same)
     238 248 253  47   0   0   0    238 248 253  44   0   0   0      .   .   .  -3   .   .   .
     244 241 246 123   0   0   0    244 241 246 124   0   0   0      .   .   .  +1   .   .   .
     243 246 253 201   0   0   0    243 245 253 205   0   0   0      .  -1   .  +4   .   .   .
     233 231 248 244  23   0   0    233 231 248 244  22   0   0      .   .   .   .  -1   .   .
     242 239 249 250 102   0   0    243 239 249 250 104   0   0     +1   .   .   .  +2   .   .

1. OUTPUT DIFFERENCE   (tolerance: rtol=0.0001, atol=0)
  1521 of 12288 values differ (12.4%); 10767 are identical
  size of the differences: 1 level: 1322 (87%), 2 levels: 143 (9%), 3 levels: 49 (3%), 4 levels: 7 (<1%)
  largest difference: 4 = 1.6% of the value range (0..255 for uint8), at row 8, col 54, channel 0: old 201 -> new 205
  direction: new higher 724, new lower 797 (mean change -0.0506) -> no direction: about as many values went up as down
  where: 64 of 64 rows, 64 of 64 columns, per channel 463/487/571; spread over the whole output

2. WHAT CHANGED (likely cause - check the evidence)
  SAME ALGORITHM, SLIGHTLY DIFFERENT ARITHMETIC
  meaning: typical when a function is re-implemented or optimised (vectorised / SIMD code, fixed-point
  instead of float, different order of additions) or built with another compiler or for another CPU;
  for an image, 4 of 255 levels is not visible
  evidence:
    - largest difference is 1.6% of the value range
    - 87% of differences are exactly 1 level
    - spread over the whole output, not in one region
    - no direction (about as many up as down)

3. WHAT TO DO
  - accept it: rerun with --atol 4
  - if you need bit-identical results across versions, pin the version (or check if the library has a bit-exact mode)
```

### How the likely cause is found (no machine learning)

The cause comes from a few deterministic checks on the differences, and every conclusion is printed
with the numbers it is based on, so you can check it. It is always a *likely* cause.

| Pattern in the output difference | Likely cause |
|---|---|
| tiny (<= `--small-change` of the range), mostly 1 level, no direction, everywhere | same algorithm, different arithmetic (SIMD / fixed-point / compiler) |
| tiny but mostly in one direction | rounding rule changed (truncate vs round); can add up over many steps |
| NEW = OLD moved by one row/column | coordinate convention changed (pixel centre, anchor) |
| only within 2 positions of the edge | border handling changed |
| every value +k, or every value x c | changed default offset / zero point, or normalisation / units |
| large, inside one region | input-specific behaviour change (edge case, threshold) |
| large, everywhere | algorithm, weights or default parameters changed |
| NaN appear / disappear | numerical problem or changed missing-value handling |
| the OLD version warned | announced change: the release notes describe it |
| also changes between two runs of OLD (`--baseline`) | non-determinism, not the update |

Honest limit: from one recording per version, non-determinism looks like a real change. On the OpenCV
data above, CLAHE without a baseline is diagnosed as "a large change in one region" (a full-width band
of rows, which is how multi-threaded code splits an image). The report therefore says *"rule out
non-determinism first: record the OLD version a second time and add --baseline"* for every cause that is
not rounding.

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

### Your own test cases, your own rules

swapsafe has no built-in test suite: **you** decide what to test (`cases()`: your images, data,
prompts, files) and how to call it (`run(x)`: any package, model, function or command line). The
same test script works for:

- **one package, two versions**: record it in two environments (e.g. OpenCV 4.14 vs 5.1)
- **two different packages** for the same job: choose the backend with an environment variable
  (or write two scripts with the same case ids), e.g. OpenCV vs Pillow, onnxruntime vs TFLite
- **two models / precisions**: FP32 vs INT8, model A vs model B

One global `--atol` rarely fits a whole test suite. `COMPARE` in the test script says, per case,
what counts as "the same". `record` saves it with the results, so `diff` applies it automatically:

```python
COMPARE = {
    "*":         {"ignore": ["elapsed_ms"], "reason": "timing is not a result"},
    "warp_*":    {"atol": 4, "reason": "new SIMD warp code; 4 grey levels are invisible for us"},
    "kmeans/*":  {"unordered": ["centers"], "fields": {"centers[*][*]": {"atol": 0.2}}},
    "legacy/*":  {"skip": True, "reason": "we no longer use this"},
}
```

Options: `atol`, `rtol`, `fields` (per-field tolerance), `ignore`, `unordered` (order of a list or
of array rows does not matter), `normalize_text`, `skip`, `reason`. The same rules can come from a
file: `swapsafe diff old new --rules rules.toml` (`[rules."warp_*"]` tables). `--no-rules` shows
everything without them.

**Rules never hide anything silently.** The report lists every rule, how many cases it matched,
and how many changes it ACCEPTED (changes the default comparison would report), and it flags rules
that match no case (a typo in a pattern).

Example: `examples/two_packages/`: "can I replace Python's `statistics` module with NumPy?"

```text
$ swapsafe diff stats_stdlib.jsonl stats_numpy.jsonl --max-change-rate 0.01
VERDICT: CHANGED - too many outputs differ - 6 of 20 outputs changed (30.00%, 95% CI [11.89%, 54.28%])

Your comparison rules (test script COMPARE):
  *       atol=1e-09; rtol=1e-09; ignore elapsed_ms  -> 20 case(s), ACCEPTED 4 change(s) ...
  mode/*  any order: modes  -> 4 case(s), ACCEPTED 4 change(s) ...

Findings (most important first):
  [BEHAVIOUR] stdev: results changed (max |diff| 0.309 = 13.4% of the value range)  (2 of 4 cases)
              e.g. stdev/small_ints: (output): 3.2219485379118615 -> 3.112698007981001
              likely cause: a different formula or default setting (not rounding)
                why: e.g. sample vs population formula (n-1 vs n), a different
                     interpolation / quantile method, different default parameters ...
              - all 4 inputs of 'stdev' changed (split by size of change)
  [BEHAVIOUR] quartiles: results changed ...
```

That is exactly the difference: `statistics.stdev` divides by n-1, NumPy's `std()` by n by default,
and the two quartile methods differ. Note that a 0.25% difference in float64 is reported as *not
rounding*: real floating-point rounding is around 1e-16, so swapsafe does not suggest simply raising
`--atol` for it.

---

## The commands

| Command | You have | Question |
|---|---|---|
| `swapsafe diff` | the **outputs** of old and new (no correct answers needed) | Does the new version still give the same outputs? What changed? |
| `swapsafe compare` | a **score** per case (pass/fail, accuracy, recall, errors, latency) | Is the new version not worse than the old one by more than my margin? |
| `swapsafe check` | several of the above in a TOML file | Is it safe on **all** of them? |
| `swapsafe show` | old + new file and a case id | Everything about one case, to confirm a finding |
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
* `--baseline old_again.jsonl` (a second recording of the old version) separates real changes
  from non-determinism.
* `--small-change 0.02` sets what counts as PRECISION (≤ 2% of the value range) vs BEHAVIOUR.
* `COMPARE` in the test script (saved by `record`) and `--rules rules.toml` set tolerances, ignored
  fields, order-independent lists and skipped cases per case; `--no-rules` switches them off.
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
      `--aggregate pooled`, `check` (several metrics), review summary with severities, hints and
      next steps, noise baseline, `show` (output difference -> likely cause -> what to do),
      per-case comparison rules (`COMPARE` in the test script / `--rules`)
- [ ] v0.3: `swapsafe run`: create the old/new environments automatically
      (`--old "onnxruntime==1.20" --new "onnxruntime==1.21"`) and compare in one command
- [ ] Detection-aware diff (match boxes by IoU), GitHub Action + PR comment, pytest plugin
- [ ] Importers: promptfoo, DeepEval, Inspect AI, lm-eval-harness

## License

MIT, by Gautam Ramesh.
