"""scripts/judge_response_anchor.py: the six-axis anchor's predictions (the code review of 2026-11-08 found no test).
The regression for the double raise fixed on 2026-11-07 (base_of reads ``reliability_cut``, and lifted raises it to the
golden-over-cut ratio once), and the anchor's prediction from a figure's base against the figure's own extrapolated
point, built by judge_response_pareto.arm_points on synthetic items.  No cells, no projections, no network."""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]


def _load(name):
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def an():
    return _load("judge_response_anchor")


@pytest.fixture(scope="module")
def jrp():
    return _load("judge_response_pareto")


def figure_points():
    """A ninth JSON's points for one arm: the measured base with per-axis rho on three axes, and an extrapolated point
    whose ``reliability`` is already raised (0.99) beside the cut share's own (0.95)."""
    per_axis = {"v1": [0.70, 0.72, 0.74], "v2": [0.68, 0.71, 0.73]}
    return {"m@k1|ninth x 3/3": dict(arm="m@k1", coverage=1 / 9, measured=True, per_axis=per_axis,
                                     rho={vk: float(np.mean(v)) for vk, v in per_axis.items()}),
            "m@k1|ninth x 1/3": dict(arm="m@k1", coverage=1 / 27, measured=True, per_axis=per_axis, rho={}),
            "m@k1|1/3": dict(arm="m@k1", coverage=1 / 3, measured=False, reliability=0.99, reliability_cut=0.95, rho={}),
            "m@k1|all": dict(arm="m@k1", coverage=1.0, measured=False, reliability=0.99, reliability_cut=0.95, rho={})}


def test_base_of_reads_the_cut_reliability(an):
    """The double raise of 2026-11-07: base_of took ``reliability``, already raised, and lifted raised it again (Jev's
    base met the 0.9999 cap and read as an implied s of 154)."""
    base = an.base_of(figure_points(), "m@k1")
    assert base[0] == pytest.approx(1 / 9) and base[2] == 0.95
    cal = dict(delta9=0.008, ratio=1.02, s=1.2)
    lift, R_g, rho_g = an.lifted(base, [0, 2], cal)
    assert R_g == pytest.approx(0.95 * 1.02)                        # raised once, not 0.99 x 1.02
    assert lift == pytest.approx(0.008) and rho_g["v1"] == pytest.approx([0.708, 0.748])
    third = (1 / 3, base[1], 0.95)                                  # at a third nothing is raised or lifted
    assert an.lifted(third, [0], cal)[:2] == (0.0, 0.95)
    assert an.base_of({}, "m@k1") is None


def test_predict_and_raw_gain(an):
    base = an.base_of(figure_points(), "m@k1")
    cal = dict(delta9=0.008, ratio=1.02, s=1.2)
    R_g = 0.95 * 1.02
    RM = 9 * R_g / (1 + 8 * R_g)
    f = 1 + 1.2 * (math.sqrt(RM / R_g) - 1)
    want = np.mean([[(r + 0.008) * f for r in v] for v in base[1].values()])
    assert an.predict(base, 1.0, [0, 1, 2], cal) == pytest.approx(want)
    assert np.isnan(an.predict(base, 1 / 27, [0, 1, 2], cal))      # below the base: nothing
    gain = an.raw_gain(base, 1.0, [0, 1, 2], cal)
    assert an.predict(base, 1.0, [0, 1, 2], cal) == pytest.approx(np.mean([[r + 0.008 for r in v] for v in base[1].values()]) + 1.2 * gain)


def test_the_anchors_prediction_reproduces_the_figures_extrapolated_point(an, jrp):
    """The anchor carries a figure's base to every response with the figure's own two-part model: on all the axes, its
    prediction is the mean over the variants of the figure's "all" point (arm_points), so the anchor's rows test the
    model the figures draw."""
    rng = np.random.default_rng(3)
    names = [f"e{i}" for i in range(30)]
    effect = {n: float(rng.normal()) for n in names}
    axes = [SimpleNamespace(axis_dir=f"ax{i}") for i in range(3)]
    items = {a.axis_dir: {(n, p, q): 50 + 10 * effect[n] + float(rng.normal(0, 15)) for n in names for p in range(5) for q in range(36)}
             for a in axes}
    proj = {"v1": {n: effect[n] + float(rng.normal(0, 0.3)) for n in names}, "v2": {n: effect[n] for n in names}}
    from scipy.stats import spearmanr
    rho_of = lambda s, ax: {vk: float(spearmanr([s[n] for n in sorted(s)], [pv[n] for n in sorted(s)])[0]) for vk, pv in proj.items()}
    data = SimpleNamespace(axes=axes, rank={n: i for i, n in enumerate(names)}, qabs={q: 3 * q + 2 for q in range(36)})
    c = dict(judge="luna", delta9=0.006, delta9_by_axis={a.axis_dir: 0.006 for a in axes}, ratio=1.03, s=1.15)
    check = {"per_judge": {"m": c}, "pooled": dict(c, judge="pooled")}
    arm = dict(key="m@k1", label="L", family="F", members=[("j", items, None)], cost_parts=[(1.0, (1e-6, 0.0))], figures=["x"])
    pts = jrp.arm_points([arm], data, {"j": "m"}, rho_of, ["v1", "v2"], check, base=1 / 9, step=9)
    base = an.base_of(pts, "m@k1")
    cal = an.arm_calibration(check, ["m"], [a.axis_dir for a in axes])
    assert an.predict(base, 1.0, [0, 1, 2], cal) == pytest.approx(np.mean(list(pts["m@k1|all"]["rho"].values())))
    assert an.predict(base, 1 / 3, [0, 1, 2], cal) == pytest.approx(np.mean(list(pts["m@k1|1/3"]["rho"].values())))
