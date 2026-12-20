"""chola-swapsafe: is the new model / package version / quantized model safe to switch to?

Two kinds of checks, both paired case by case:

* ``compare``: per-case SCORES (pass/fail or numbers) of an old and a new system,
  verdict SAFE / BETTER / WORSE / NOT_ENOUGH_DATA relative to a margin.
* ``compare_outputs`` (CLI: ``swapsafe diff``): raw OUTPUTS, no correct answers
  needed; verdict on the share of cases whose output changed.
"""

from .agreement import AgreementResult, OutputRecord, compare_outputs, plan_change_rate
from .align import AlignedData, Record, align
from .compare import CompareResult, compare
from .decision import Verdict, decide
from .planner import plan_binary, plan_continuous

__all__ = [
    "AgreementResult",
    "AlignedData",
    "CompareResult",
    "OutputRecord",
    "Record",
    "Verdict",
    "align",
    "compare",
    "compare_outputs",
    "decide",
    "plan_binary",
    "plan_change_rate",
    "plan_continuous",
]

__version__ = "0.2.1.dev0"
