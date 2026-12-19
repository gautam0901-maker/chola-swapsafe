"""Command line: ``swapsafe compare``, ``swapsafe diff`` and ``swapsafe plan``.

Exit codes for ``compare`` and ``diff`` (useful in CI):
  0 = SAFE or BETTER, 1 = WORSE / CHANGED, 2 = NOT_ENOUGH_DATA, 3 = input/usage error
"""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .agreement import compare_outputs, plan_change_rate
from .align import AlignmentError, align
from .compare import compare
from .io import InputError, load_outputs, load_records
from .planner import plan_binary, plan_continuous
from .report import (
    agreement_to_json,
    agreement_to_markdown,
    agreement_to_text,
    to_json,
    to_markdown,
    to_text,
)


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
        "--mode", choices=["auto", "exact", "numeric", "argmax"], default="auto",
        help="exact: labels/text; numeric: numbers within tolerance; argmax: top-1 class of a vector "
        "(auto: numeric if all outputs are numbers, else exact)",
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
    d.add_argument("--format", choices=["text", "markdown", "json"], default="text")
    d.add_argument("--show-changed", type=int, default=10)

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


def main(argv: list[str] | None = None) -> int:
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
            res = compare_outputs(
                load_outputs(args.old, **kw),
                load_outputs(args.new, **kw),
                args.max_change_rate,
                mode=args.mode,
                rtol=args.rtol,
                atol=args.atol,
                normalize_text=args.normalize_text,
                allow_missing=args.allow_missing,
                confidence=args.confidence,
                accuracy_margin=args.margin,
            )
            if args.format == "json":
                print(agreement_to_json(res))
            elif args.format == "markdown":
                print(agreement_to_markdown(res, args.show_changed))
            else:
                print(agreement_to_text(res, args.show_changed))
            code = res.verdict.exit_code
            if res.accuracy is not None:
                code = max(code, res.accuracy.verdict.exit_code)
            return code

        old = load_records(args.old, score_field=args.score_field, case_field=args.case_field)
        new = load_records(args.new, score_field=args.score_field, case_field=args.case_field)
        data = align(old, new, allow_missing=args.allow_missing)
        res = compare(data, args.margin, confidence=args.confidence, lower_is_better=args.lower_is_better)
    except (InputError, AlignmentError, ValueError) as e:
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
