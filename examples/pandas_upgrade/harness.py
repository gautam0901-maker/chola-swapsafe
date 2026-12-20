"""Example harness: does upgrading pandas change what my data code returns?

Record it once per environment, then compare:

    # environment with the old pandas
    swapsafe record examples/pandas_upgrade/harness.py -o pandas_old.jsonl
    # environment with the new pandas
    swapsafe record examples/pandas_upgrade/harness.py -o pandas_new.jsonl

    swapsafe diff pandas_old.jsonl pandas_new.jsonl --max-change-rate 0.05

Each case is a small, everyday pandas operation. run() returns the result
together with its dtype, so dtype changes show up as well as value changes.
"""

import numpy as np
import pandas as pd

PACKAGES = ["pandas", "numpy"]


def _describe(obj):
    """Return the result plus its type information, in a comparable form."""
    if isinstance(obj, pd.DataFrame):
        return {
            "kind": "DataFrame",
            "dtypes": {str(c): str(t) for c, t in obj.dtypes.items()},
            "index": [str(i) for i in obj.index],
            "values": obj.astype(object).where(obj.notna(), None).values.tolist(),
        }
    if isinstance(obj, pd.Series):
        return {
            "kind": "Series",
            "dtype": str(obj.dtype),
            "index": [str(i) for i in obj.index],
            "values": obj.astype(object).where(obj.notna(), None).tolist(),
        }
    if isinstance(obj, pd.Index):
        return {"kind": "Index", "dtype": str(obj.dtype), "values": [str(v) for v in obj]}
    return obj


def _df():
    return pd.DataFrame({
        "city": ["Emden", "Leer", "Emden", "Oldenburg", None],
        "temp": [3.5, 4.0, np.nan, 2.5, 1.0],
        "count": [1, 2, 3, 4, 5],
        "cat": pd.Categorical(["a", "b", "a", "c", "b"], categories=["a", "b", "c", "d"]),
    })


def _chained_assignment():
    df = _df()
    df["count"][0] = 100  # classic chained assignment
    return df["count"]


OPS = {
    "string_column_dtype": lambda: _df()["city"],
    "string_from_list": lambda: pd.Series(["x", "y", None]),
    "str_upper": lambda: _df()["city"].str.upper(),
    "groupby_mean": lambda: _df().groupby("city")["temp"].mean(),
    "groupby_categorical": lambda: _df().groupby("cat")["count"].sum(),
    "value_counts": lambda: _df()["city"].value_counts(),
    "describe": lambda: _df()[["temp", "count"]].describe().round(6),
    "fillna_mean": lambda: _df()["temp"].fillna(_df()["temp"].mean()),
    "rolling_mean": lambda: _df()["count"].rolling(2).mean(),
    "date_range_hourly": lambda: pd.date_range("2026-01-01", periods=3, freq="H"),
    "date_range_monthly": lambda: pd.date_range("2026-01-01", periods=3, freq="M"),
    "to_datetime_mixed": lambda: pd.Series(pd.to_datetime(["2026-01-05", "05/01/2026"], format="mixed")),
    "resample_sum": lambda: pd.Series(range(6), index=pd.date_range("2026-01-01", periods=6, freq="D"))
    .resample("2D").sum(),
    "merge_inner": lambda: _df().merge(pd.DataFrame({"city": ["Emden", "Leer"], "pop": [50000, 34000]}),
                                       on="city"),
    "pivot_table": lambda: _df().pivot_table(index="city", values="count", aggfunc="sum"),
    "concat_rows": lambda: pd.concat([_df().head(2), _df().tail(2)]),
    "chained_assignment": _chained_assignment,
    "astype_str": lambda: _df()["count"].astype(str),
    "replace_values": lambda: _df()["city"].replace({"Emden": "EMD"}),
    "sum_with_none": lambda: pd.Series([1, None, 3]).sum(),
    "int_division": lambda: pd.Series([1, 2, 3]) // 2,
    "unique_cities": lambda: list(_df()["city"].dropna().unique()),
    "applymap_or_map": lambda: _df()[["count"]].map(lambda v: v * 2),
    "quantile": lambda: _df()["temp"].quantile([0.25, 0.5, 0.75]),
}


def cases():
    return {name: name for name in OPS}


def run(name):
    return _describe(OPS[name]())
