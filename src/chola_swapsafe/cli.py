"""Command line: ``swapsafe compare | diff | show | check | init | record | plan``.

Exit codes for ``compare`` and ``diff`` (useful in CI):
  0 = SAFE or BETTER, 1 = WORSE / CHANGED, 2 = NOT_ENOUGH_DATA, 3 = input/usage error
"""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .agreement import compare_outputs, plan_change_rate
from .align import AlignmentError, align
from .check import ConfigError, overall, run_checks
from .check import to_markdown as check_md
from .check import to_text as check_text
from .compare import compare
from .init import write_harness
from .io import InputError, load_meta, load_outputs, load_records
from .planner import plan_binary, plan_continuous
from .record import HarnessError, record
from .report import (
    agreement_to_json,
    agreement_to_markdown,
    agreement_to_text,
    to_json,
    to_markdown,
    to_text,
)
from .review import build_review
from .show import show_case


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="swapsafe",
        description="Is the new model / package version / quantized model safe to switch to?",
    )
    p.add_argument("--version", action="version", version=f"chola-swapsafe {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compare", help="compare per-case SCORES (pass/fail or numbers) of old vs new")
    c.add_argument("old", help="results of the current system (.csv/.jsonl/.json)")
    c.add_argument("new", help="results of the candidate system")
    c.add_argument(
        "--margin", type=float, required=True,
        help="largest drop you accept, in score units (0.02 = 2 points for pass rates). "
        "Choose it BEFORE looking at results.",
    )
    c.add_argument("--confidence", type=float, default=0.95)
    c.add_argument("--lower-is-better", action="store_true", help="e.g. error rate, latency")
    c.add_argument(
        "--aggregate", choices=["mean", "pooled"], default="mean",
        help="mean: average per case, every case counts equally; pooled: all items / all runs "
        "together (e.g. detection recall over all objects), cases used as clusters",
    )
    c.add_argument("--allow-missing", action="store_true", help="drop cases present on one side only")
    c.add_argument("--score-field", default=None, help="name of the score column/key")
    c.add_argument("--case-field", default=None, help="name of the case id column/key")
    c.add_argument("--format", choices=["text", "markdown", "json"], default="text")
    c.add_argument("--show-regressions", type=int, default=10)

    d = sub.add_parser(
        "diff",
        help="compare raw OUTPUTS of old vs new (no correct answers needed): "
        "package upgrades, runtime swaps, quantization",
    )
    d.add_argument("old", help="outputs of the current system (.csv/.jsonl/.json)")
    d.add_argument("new", help="outputs of the candidate system")
    d.add_argument(
        "--max-change-rate", type=float, required=True,
        help="largest share of cases whose output may change (0.01 = 1%%). Choose it BEFORE looking.",
    )
    d.add_argument(
        "--mode", choices=["auto", "exact", "numeric", "argmax", "structured"], default="auto",
        help="exact: labels/text; numeric: numbers within tolerance; argmax: top-1 class of a vector; "
        "structured: dicts/lists/arrays field by field with a 'what changed' summary "
        "(auto: structured for dicts, numeric for numbers, else exact)",
    )
    d.add_argument(
        "--max-slowdown", type=float, default=None,
        help="if both files have time_ms: fail when new/old time is above this (1.2 = 20%% slower)",
    )
    d.add_argument("--rtol", type=float, default=1e-4, help="relative tolerance (numeric mode)")
    d.add_argument("--atol", type=float, default=1e-5, help="absolute tolerance (numeric mode)")
    d.add_argument("--normalize-text", action="store_true", help="ignore whitespace differences")
    d.add_argument(
        "--margin", type=float, default=None,
        help="if both files contain targets: also check accuracy with this margin",
    )
    d.add_argument("--confidence", type=float, default=0.95)
    d.add_argument("--allow-missing", action="store_true")
    d.add_argument("--output-field", default=None, help="name of the output column/key")
    d.add_argument("--case-field", default=None)
    d.add_argument("--target-field", default=None)
    d.add_argument(
        "--rules", default=None, metavar="FILE",
        help="comparison rules (.toml / .json), added after the COMPARE rules saved from the test script",
    )
    d.add_argument("--no-rules", action="store_true",
                    help="ignore all comparison rules (COMPARE in the test script and --rules)")
    d.add_argument(
        "--baseline", default=None, metavar="OLD_AGAIN",
        help="a second recording of the OLD version: cases that change even without the update "
        "are marked as noise and left out of the verdict",
    )
    d.add_argument(
        "--small-change", type=float, default=0.02,
        help="number changes up to this share of the value range count as PRECISION, not "
        "BEHAVIOUR (default 0.02 = 2%%)",
    )
    d.add_argument("--no-review", action="store_true", help="only the statistics, no review summary")
    d.add_argument("--format", choices=["text", "markdown", "json"], default="text")
    d.add_argument("--show-changed", type=int, default=10)

    r = sub.add_parser(
        "record",
        help="run a test script (harness with cases() and run(x)) and save outputs, crashes and timing",
    )
    r.add_argument("harness", help="Python file defining cases() and run(x)")
    r.add_argument("-o", "--output", required=True, help="where to write the results (.jsonl)")
    r.add_argument("--repeat", type=int, default=1, help="calls per case; the median time is kept")
    r.add_argument("--warmup", type=int, default=1, help="untimed calls before recording")

    it = sub.add_parser(
        "init",
        help="write a ready-to-edit test script for a target: model.onnx, package.module:function, "
        "or a command line",
    )
    it.add_argument("target", help='e.g. model.onnx | numpy:sort | "mytool --in {input}"')
    it.add_argument("-o", "--output", default="harness.py")
    it.add_argument("--kind", choices=["onnx", "function", "cli"], default=None,
                    help="override the detected kind")
    it.add_argument("--force", action="store_true", help="overwrite an existing file")

    sh = sub.add_parser("show", help="show everything about one case (to confirm a finding)")
    sh.add_argument("old")
    sh.add_argument("new")
    sh.add_argument("--case", required=True, help="case id, as listed in the diff report")
    sh.add_argument("--rtol", type=float, default=1e-4)
    sh.add_argument("--atol", type=float, default=1e-5)
    sh.add_argument("--normalize-text", action="store_true")
    sh.add_argument("--limit", type=int, default=8, help="differing positions to list per array")
    sh.add_argument("--save", default=None, metavar="DIR",
                    help="also write the complete OLD and NEW outputs to DIR (JSON; PNG + difference image for images)")
    sh.add_argument("--rules", default=None, metavar="FILE", help="comparison rules file (.toml/.json)")
    sh.add_argument("--no-rules", action="store_true", help="ignore all comparison rules")
    sh.add_argument("--baseline", metavar="OLD_AGAIN",
                    help="second recording of the OLD version: tells if this case is just non-deterministic")
    sh.add_argument("--small-change", type=float, default=0.02,
                    help="differences up to this share of the value range count as rounding (default 0.02)")

    ck = sub.add_parser("check", help="run several checks from a TOML file; SAFE only if all pass")
    ck.add_argument("config", help="e.g. swapsafe.toml")
    ck.add_argument("--var", action="append", default=[], metavar="NAME=VALUE",
                    help="set/override a [vars] value, e.g. --var variant=int8 (repeatable)")
    ck.add_argument("--format", choices=["text", "markdown"], default="text")

    pl = sub.add_parser("plan", help="how many test cases do I need?")
    g = pl.add_mutually_exclusive_group(required=True)
    g.add_argument("--discordance", type=float, help="(compare) share of cases where old and new disagree")
    g.add_argument("--sd", type=float, help="(compare) std. deviation of per-case score differences")
    g.add_argument("--max-change-rate", type=float, help="(diff) largest share of outputs that may change")
    pl.add_argument("--margin", type=float, help="(compare) largest drop you accept")
    pl.add_argument("--expected-rate", type=float, default=0.0, help="(diff) change rate you expect")
    pl.add_argument("--power", type=float, default=0.8)
    pl.add_argument("--confidence", type=float, default=0.95)
    pl.add_argument("--expected-diff", type=float, default=0.0)
    return p


def _plan(args: argparse.Namespace) -> int:
    if args.max_change_rate is not None:
        n = plan_change_rate(args.max_change_rate, args.expected_rate, args.confidence)
        if n is None:
            print("Impossible: the expected change rate is not below the limit.")
            return 3
        print(
            f"About {n} cases are needed to show that at most {args.max_change_rate:.2%} of outputs "
            f"change (if {args.expected_rate:.2%} change; confidence {args.confidence:.0%})."
        )
        return 0
    if args.margin is None:
        raise ValueError("--margin is required with --discordance or --sd")
    if args.discordance is not None:
        n = plan_binary(args.margin, args.discordance, args.power, args.confidence, args.expected_diff)
    else:
        n = plan_continuous(args.margin, args.sd, args.power, args.confidence, args.expected_diff)
    print(
        f"About {n} paired test cases are needed "
        f"(margin {args.margin}, power {args.power:.0%}, confidence {args.confidence:.0%})."
    )
    return 0


def _resolve_rules(args, old_path: str, new_path: str):
    """COMPARE rules saved in the recordings (NEW first, else OLD) + an optional --rules file."""
    from .rules import Rules, load_rules_file, parse_rules
    if getattr(args, "no_rules", False):
        return None, ["comparison rules switched off (--no-rules)"]
    notes: list[str] = []
    rules = Rules()
    mo, mn = load_meta(old_path) or {}, load_meta(new_path) or {}
    co, cn = mo.get("compare_rules"), mn.get("compare_rules")
    if cn is not None or co is not None:
        rules = parse_rules(cn if cn is not None else co, "test script COMPARE")
        if co is not None and cn is not None and co != cn:
            notes.append("the COMPARE rules differ between the OLD and NEW recordings; using the NEW ones")
    if getattr(args, "rules", None):
        rules = rules.merged(load_rules_file(args.rules))
    return (rules if rules else None), notes


def main(argv: list[str] | None = None) -> int:
    # Windows consoles / redirected output may not be UTF-8: never crash while printing
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    args = _parser().parse_args(argv)
    try:
        if args.cmd == "plan":
            return _plan(args)

        if args.cmd == "diff":
            kw = {
                "output_field": args.output_field,
                "case_field": args.case_field,
                "target_field": args.target_field,
            }
            old_recs = load_outputs(args.old, **kw)
            new_recs = load_outputs(args.new, **kw)
            rules, rule_notes = _resolve_rules(args, args.old, args.new)
            res = compare_outputs(
                old_recs,
                new_recs,
                args.max_change_rate,
                mode=args.mode,
                rtol=args.rtol,
                atol=args.atol,
                normalize_text=args.normalize_text,
                allow_missing=args.allow_missing,
                confidence=args.confidence,
                accuracy_margin=args.margin,
                max_slowdown=args.max_slowdown,
                baseline=load_outputs(args.baseline, **kw) if args.baseline else None,
                rules=rules,
            )
            rv = None
            if not args.no_review:
                rv = build_review(res, old_recs, args.old, args.new, load_meta(args.old),
                                  load_meta(args.new), small_change=args.small_change,
                                  new=new_recs, rtol=args.rtol, atol=args.atol,
                                  baseline_path=args.baseline)
                rv.env_notes += rule_notes
                if args.rules:
                    rv.inspect_cmd = rv.inspect_cmd.replace(" --case ", f' --rules "{args.rules}" --case ')
            if args.format == "json":
                print(agreement_to_json(res, rv))
            elif args.format == "markdown":
                print(agreement_to_markdown(res, args.show_changed, rv))
            else:
                print(agreement_to_text(res, args.show_changed, rv))
            code = res.verdict.exit_code
            if res.accuracy is not None:
                code = max(code, res.accuracy.verdict.exit_code)
            if res.speed is not None and res.speed.verdict is not None:
                code = max(code, res.speed.verdict.exit_code)
            return code

        if args.cmd == "show":
            if args.save:
                from .show import save_case
                files = save_case(load_outputs(args.old), load_outputs(args.new), args.case, args.save)
                print("Saved the complete outputs (open them in your own tools):")
                for f in files:
                    print(f"  {f}")
                print()
            print(show_case(load_outputs(args.old), load_outputs(args.new), args.case,
                            rtol=args.rtol, atol=args.atol, normalize_text=args.normalize_text,
                            limit=args.limit,
                            baseline=load_outputs(args.baseline) if args.baseline else None,
                            rules=_resolve_rules(args, args.old, args.new)[0],
                            small_change=args.small_change))
            return 0

        if args.cmd == "check":
            overrides = {}
            for item in args.var:
                if "=" not in item:
                    raise ValueError(f"--var needs NAME=VALUE, got '{item}'")
                k, v = item.split("=", 1)
                overrides[k.strip()] = v.strip()
            outcomes = run_checks(args.config, overrides)
            title = ", ".join(f"{k}={v}" for k, v in overrides.items())
            fmt = check_md if args.format == "markdown" else check_text
            print(fmt(outcomes, title))
            return overall(outcomes).exit_code

        if args.cmd == "init":
            kind = write_harness(args.target, args.output, args.kind, args.force)
            what = {"onnx": "an ONNX model", "function": "a Python function", "cli": "a command line"}[kind]
            print(
                f"Detected {what} -> wrote {args.output}\n"
                f"Next: check cases() in {args.output} (use your real inputs if you can), then\n"
                f"  swapsafe record {args.output} -o old.jsonl     (old environment)\n"
                f"  swapsafe record {args.output} -o new.jsonl     (new environment)\n"
                f"  swapsafe diff old.jsonl new.jsonl --max-change-rate 0.01"
            )
            return 0

        if args.cmd == "record":
            meta = record(args.harness, args.output, repeat=args.repeat, warmup=args.warmup,
                          progress=True)
            env = meta["environment"]
            pk = ", ".join(f"{k} {v}" for k, v in env["packages"].items()) or "none listed (set PACKAGES)"
            print(
                f"Recorded {meta['cases']} cases ({meta['errors']} crashed) in {meta['total_seconds']} s "
                f"-> {args.output}\n  Python {env['python']} on {env['platform']}\n  Packages: {pk}"
            )
            return 0

        old = load_records(args.old, score_field=args.score_field, case_field=args.case_field)
        new = load_records(args.new, score_field=args.score_field, case_field=args.case_field)
        data = align(old, new, allow_missing=args.allow_missing)
        res = compare(data, args.margin, confidence=args.confidence,
                      lower_is_better=args.lower_is_better, aggregate=args.aggregate)
    except (InputError, AlignmentError, HarnessError, ConfigError, ValueError) as e:
        print(f"swapsafe: error: {e}", file=sys.stderr)
        return 3

    if args.format == "json":
        print(to_json(res))
    elif args.format == "markdown":
        print(to_markdown(res, args.show_regressions))
    else:
        print(to_text(res, args.show_regressions))
    return res.verdict.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
