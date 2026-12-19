"""Command line: ``swapsafe compare`` and ``swapsafe plan``.

Exit codes for ``compare`` (useful in CI):
  0 = SAFE or BETTER, 1 = WORSE, 2 = NOT_ENOUGH_DATA, 3 = input/usage error
"""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .align import AlignmentError, align
from .compare import compare
from .io import InputError, load_records
from .planner import plan_binary, plan_continuous
from .report import to_json, to_markdown, to_text


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="swapsafe", description="Is the new model/prompt/quantized model safe to switch to?"
    )
    p.add_argument("--version", action="version", version=f"chola-swapsafe {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compare", help="compare old vs new per-case results")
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

    pl = sub.add_parser("plan", help="how many test cases do I need?")
    pl.add_argument("--margin", type=float, required=True)
    g = pl.add_mutually_exclusive_group(required=True)
    g.add_argument("--discordance", type=float, help="share of cases where old and new disagree (pass/fail)")
    g.add_argument("--sd", type=float, help="std. deviation of per-case score differences (continuous)")
    pl.add_argument("--power", type=float, default=0.8)
    pl.add_argument("--confidence", type=float, default=0.95)
    pl.add_argument("--expected-diff", type=float, default=0.0)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.cmd == "plan":
            if args.discordance is not None:
                n = plan_binary(args.margin, args.discordance, args.power, args.confidence, args.expected_diff)
            else:
                n = plan_continuous(args.margin, args.sd, args.power, args.confidence, args.expected_diff)
            print(f"About {n} paired test cases are needed "
                  f"(margin {args.margin}, power {args.power:.0%}, confidence {args.confidence:.0%}).")
            return 0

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
