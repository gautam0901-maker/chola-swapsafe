"""Diagnosis of array differences (facts first, then likely cause) and the new show layout."""

import json

import numpy as np
import pytest

from chola_swapsafe.agreement import OutputRecord
from chola_swapsafe.diagnose import array_facts, diagnose, facts_lines
from chola_swapsafe.show import show_case

rng = np.random.default_rng(0)
SMOOTH = np.clip(np.cumsum(rng.normal(0, 3, (48, 48)), 1) + 128, 0, 255).round()
IMG = rng.integers(0, 256, (48, 48, 3)).astype(float)


def _rounding_pair():
    noise = rng.choice([-1, 0, 0, 0, 1], size=IMG.shape)
    noise[0, 0, 0] = 3
    return IMG, np.clip(IMG + noise, 0, 255)


@pytest.mark.parametrize("name,a,b,dtype,kind", [
    ("shift", SMOOTH, np.roll(SMOOTH, 1, axis=1), "uint8", "shift"),
    ("border", SMOOTH, np.where(np.pad(np.zeros((44, 44)), 2, constant_values=1) > 0, 0, SMOOTH), "uint8", "border"),
    ("offset", SMOOTH, SMOOTH + 3, "float64", "offset"),
    ("scale", SMOOTH / 255 + 0.1, (SMOOTH / 255 + 0.1) * 2, "float64", "scale"),
    ("bias", IMG, np.clip(IMG + (rng.random(IMG.shape) < 0.2), 0, 255), "uint8", "rounding_bias"),
    ("region", SMOOTH, np.where((np.arange(48)[:, None] < 10) & (np.arange(48)[None, :] < 10),
                                255 - SMOOTH, SMOOTH), "uint8", "region"),
    ("nan", SMOOTH, np.where(SMOOTH > np.percentile(SMOOTH, 90), np.nan, SMOOTH), "float64", "nan"),
    ("large", SMOOTH, 255 - SMOOTH, "uint8", "large"),
])
def test_diagnose_patterns(name, a, b, dtype, kind):
    f = array_facts(a, b, 1e-4, 0, dtype)
    d = diagnose(f, 0.02, "1", has_baseline=True)
    assert d is not None and d.kind == kind, (name, d and d.kind)
    assert d.evidence and d.todo


def test_rounding_facts_and_cause():
    a, b = _rounding_pair()
    f = array_facts(a, b, 1e-4, 0, "uint8")
    lines = facts_lines(f)
    assert "values differ" in lines[0]
    assert any("1 level" in x for x in lines) and any("no direction" in x for x in lines)
    d = diagnose(f, 0.02, "3")
    assert d.kind == "rounding" and "--atol 3" in d.todo[0]
    assert "not visible" in d.meaning


def test_no_baseline_warns_for_non_rounding():
    f = array_facts(SMOOTH, np.roll(SMOOTH, 1, axis=1), 1e-4, 0, "uint8")
    d = diagnose(f, 0.02, None, has_baseline=False)
    assert "--baseline" in d.todo[0]
    band = SMOOTH.copy()
    band[5:15] = 255 - band[5:15]
    d2 = diagnose(array_facts(SMOOTH, band, 1e-4, 0, "uint8"), 0.02, None)
    assert any("full-width band" in e for e in d2.evidence)


def test_identical_gives_none():
    assert diagnose(array_facts(SMOOTH, SMOOTH, 1e-4, 0, "uint8")) is None


def _rec(cid, arr, dtype="uint8"):
    return OutputRecord(cid, {"__ndarray__": arr.tolist(), "shape": list(arr.shape), "dtype": dtype}, time_ms=1.0)


def test_show_order_facts_then_cause_then_todo():
    a, b = _rounding_pair()
    out = show_case([_rec("w/0", a)], [_rec("w/0", b)], "w/0", atol=0)
    i1, i2, i3 = out.index("1. OUTPUT DIFFERENCE"), out.index("2. WHAT CHANGED"), out.index("3. WHAT TO DO")
    assert i1 < i2 < i3 < out.index("Details")
    assert "SAME ALGORITHM, SLIGHTLY DIFFERENT ARITHMETIC" in out
    assert "single run is not a benchmark" in out
    out.encode("ascii")


def test_show_baseline_marks_noise():
    a, b = _rounding_pair()
    out = show_case([_rec("c/0", a)], [_rec("c/0", b)], "c/0", atol=0, baseline=[_rec("c/0", b)])
    assert "ALSO changes between two runs" in out and "non-deterministic" in out
    assert "SAME ALGORITHM" not in out


def test_review_has_output_and_cause(tmp_path, capsys):
    from chola_swapsafe.cli import main
    a, b = _rounding_pair()
    old, new = tmp_path / "o.jsonl", tmp_path / "n.jsonl"
    for p, arr in ((old, a), (new, b)):
        with open(p, "w") as fh:
            fh.writelines(json.dumps({"case_id": f"warp/{k}", "output": {"__ndarray__": arr.tolist(),
                                     "shape": list(arr.shape), "dtype": "uint8"}}) + "\n" for k in range(3))
            fh.write(json.dumps({"case_id": "same/0", "output": 1}) + "\n")
    main(["diff", str(old), str(new), "--max-change-rate", "0.05", "--atol", "0"])
    out = capsys.readouterr().out
    i_out = out.index("output: ")
    i_cause = out.index("likely cause: same algorithm, slightly different arithmetic (3 of 3 cases)")
    assert i_out < i_cause


def test_details_exclude_noise(tmp_path, capsys):
    """Field summary and group lines must not count baseline-unstable cases."""
    from chola_swapsafe.cli import main
    a, b = _rounding_pair()
    files = {}
    for name in ("o", "n", "o2"):
        p = tmp_path / f"{name}.jsonl"
        with open(p, "w") as fh:
            for k in range(3):
                arr = b if name == "n" else a
                fh.write(json.dumps({"case_id": f"warp/{k}", "output": {"__ndarray__": arr.tolist(),
                                     "shape": list(arr.shape), "dtype": "uint8"}}) + "\n")
            fh.write(json.dumps({"case_id": "rand/0", "output": {"o": 1, "n": 2, "o2": 3}[name]}) + "\n")
            fh.write(json.dumps({"case_id": "same/0", "output": 7}) + "\n")
        files[name] = str(p)
    main(["diff", files["o"], files["n"], "--max-change-rate", "0.05", "--atol", "0",
          "--baseline", files["o2"]])
    out = capsys.readouterr().out
    assert "non-deterministic (baseline, left out): rand 1 of 1" in out
    assert "Changed cases (3 + 1 non-deterministic, marked [noise])" in out
    assert "[noise] rand/0" in out
    assert "--atol 0 --case" in out


def test_show_starts_with_raw_outputs_side_by_side():
    old = [OutputRecord("p/0", {"index": ["a", "b", "c"], "values": [100, 2, 3]})]
    new = [OutputRecord("p/0", {"index": ["a", "b", "c"], "values": [1, 2, 3]})]
    out = show_case(old, new, "p/0")
    i0, i1 = out.index("0. THE OUTPUTS"), out.index("1. OUTPUT DIFFERENCE")
    assert i0 < i1
    raw = out[i0:i1]
    star = [ln for ln in raw.splitlines() if ln.startswith("  *")]
    assert len(star) == 1 and "100" in star[0] and "| " in star[0]


def test_show_array_window_has_old_new_and_delta():
    a, b = _rounding_pair()
    out = show_case([_rec("w/0", a)], [_rec("w/0", b)], "w/0", atol=0)
    raw = out[out.index("0. THE OUTPUTS"):out.index("1. OUTPUT DIFFERENCE")]
    assert "NEW - OLD" in raw and "+3" in raw and "channel 0" in raw


def test_save_case_writes_json_and_png(tmp_path):
    from chola_swapsafe.show import save_case
    a, b = _rounding_pair()
    files = save_case([_rec("w/0", a)], [_rec("w/0", b)], "w/0", str(tmp_path))
    names = sorted(p.split("/")[-1].split("\\")[-1] for p in files)
    assert "w_0.old.json" in names and "w_0.new.png" in names
    assert any(n.startswith("w_0.diff_x") for n in names)
    assert (tmp_path / "w_0.old.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_review_finding_has_raw_line(tmp_path, capsys):
    from chola_swapsafe.cli import main
    a, b = _rounding_pair()
    old, new = tmp_path / "o.jsonl", tmp_path / "n.jsonl"
    for p, arr in ((old, a), (new, b)):
        with open(p, "w") as fh:
            fh.write(json.dumps({"case_id": "warp/0", "output": {"__ndarray__": arr.tolist(),
                                 "shape": list(arr.shape), "dtype": "uint8"}}) + "\n")
    main(["diff", str(old), str(new), "--max-change-rate", "0.05", "--atol", "0"])
    out = capsys.readouterr().out
    assert "raw (warp/0, row 0" in out and "old [" in out and "-> new [" in out
