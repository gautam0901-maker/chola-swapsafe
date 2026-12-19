"""chola-swapsafe: is the new model safe to switch to?

Compare per-case eval results of an old and a new system (model, prompt,
quantized model, ...) and get a paired, statistically honest verdict:
SAFE / BETTER / WORSE / NOT_ENOUGH_DATA, relative to a margin you choose.
"""

from .align import AlignedData, Record, align
from .compare import CompareResult, compare
from .decision import Verdict, decide
from .planner import plan_binary, plan_continuous

__all__ = [
    "AlignedData",
    "CompareResult",
    "Record",
    "Verdict",
    "align",
    "compare",
    "decide",
    "plan_binary",
    "plan_continuous",
]

__version__ = "0.1.0.dev0"
