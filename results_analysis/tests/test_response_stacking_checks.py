"""scripts/response_stacking_checks.py (the code review of 2026-11-08, § A10): the judge's stacking format and settled
design are read from its figure JSON (``--judge haiku`` crashed on the hard-coded plain format once Haiku's became
labelled), and a comparison whose arm is absent is skipped, never an IndexError.  On small synthetic figure JSONs."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
VARIANTS = ["s0_l25_raw", "s0_l49_raw", "s6_l25_raw", "s6_l49_raw"]


@pytest.fixture()
def sc():
    spec = importlib.util.spec_from_file_location("response_stacking_checks", REPO / "scripts" / "response_stacking_checks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def arm_points(arm, base_rho, base_cost, figures, n_axes=5, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for m, key in ((1, "ninth x 1/3"), (2, "ninth x 2/3"), (3, "ninth x 3/3")):
        per_axis = {v: list(base_rho + 0.002 * m + rng.normal(0, 0.01, n_axes)) for v in VARIANTS}
        out[f"{arm}|{key}"] = dict(arm=arm, measured=True, figures=figures, cost=base_cost * m / 3, coverage=m / 27,
                                   rho={v: float(np.mean(x)) for v, x in per_axis.items()}, per_axis=per_axis)
    for key, f in (("1/3", 3), ("all", 9)):
        out[f"{arm}|{key}"] = dict(arm=arm, measured=False, figures=figures, cost=base_cost * f,
                                   rho={v: base_rho + 0.01 * f / 9 for v in VARIANTS})
    return out


def haiku_json(path: Path, config_extra=None):
    """Haiku's 61-axis JSON: labelled stacking at k=2 and 4 (no k=6), the settled 15% at k=4 also in plain (the formats
    figure), one axis a call."""
    m = "claude-haiku-5-5"
    pts = arm_points(f"{m}@k1", 0.70, 90, ["luna61", "answers", "formats"])
    for k in (2, 4):
        pts.update(arm_points(f"{m}@rk_plk{k}", 0.71, 30 / k, ["luna61"], seed=k))
        for s in (10, 15, 20, 25):
            figs = ["luna61"] + (["settled_formats"] if (k, s) == (4, 15) else [])
            pts.update(arm_points(f"{m}@rk_plx{s}k{k}", 0.72 + s / 1000, 30 / k + s / 5, figs, seed=k * 100 + s))
    pts.update(arm_points(f"{m}@rk_pnx15k4", 0.72, 40, ["settled_formats"], seed=9))
    config = {"judge": "haiku", "model": m, "variants": VARIANTS, "axes_file": "x.tsv", **(config_extra or {})}
    path.write_text(json.dumps({"result": {"config": config, "points": pts,
                                           "left_out_folds": {f"{m}@rk_plx15k4": {"a_vs_b": 9}}}}))


@pytest.mark.parametrize("config_extra", [None, {"stack_format": "rk_pl", "settled": [4, 0.15]}])
def test_the_settled_design_is_read_from_the_json(sc, tmp_path, config_extra):
    f = tmp_path / "judge_response_pareto_61_haiku.json"
    haiku_json(f, config_extra)
    assert sc.settled_design(sc.Points(f)) == ("rk_pl", 4, 15)


def test_judge_haiku_runs_and_skips_absent_arms(sc, tmp_path, capsys):
    """Bug class: the hard-coded rk_pn arms were absent from Haiku's labelled JSON and equal_cost indexed an empty curve."""
    haiku_json(tmp_path / "judge_response_pareto_61_haiku.json")
    assert sc.main(["--judge", "haiku", "--pareto_dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "rk_pl stacking (settled: k=4, worst 15%)" in out
    assert "(4) the chosen design, 15% out at k=4" in out
    assert "absent from the JSON: claude-haiku-5-5@rk_plx10k6" in out          # k=6 was not judged: skipped
    assert "rk_plx15k4   all" in out and "left out (folds of 9): a_vs_b 9" in out
    assert "Traceback" not in out


def test_an_absent_arm_is_skipped_not_an_index_error(sc, tmp_path):
    f = tmp_path / "x.json"
    haiku_json(f)
    P = sc.Points(f)
    assert P.equal_cost("claude-haiku-5-5@nothing", "claude-haiku-5-5@k1") is None
    sc.LUNA = "claude-haiku-5-5"
    P.report("claude-haiku-5-5@nothing", "claude-haiku-5-5@k1", "n")      # prints, does not raise
