"""scripts/judge_response_share_rate.py (2026-11-07): the share rows, the slopes and the stopping rule on a fake figure
JSON's points; since 2026-11-08 (the code review's § A10 and § D) the guards: a missing slope stops nothing, a reading
needs two shares with a third and an all point, the figure JSON is chosen by content, a third dump's base is read as the
third, the stop under the calibration's spread of s, and quality as 1 / (1 - mean rho).  Pure functions only."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def sr():
    spec = importlib.util.spec_from_file_location("judge_response_share_rate", REPO / "scripts" / "judge_response_share_rate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


COV = {"ninth x 3/3": 1 / 9, "1/3": 1 / 3, "all": 1.0, "lift": 1 / 9}


def fake_points(rhos, costs, model="m", fmt="f", k=4, s=1.2, coverage=True):
    """points for the given shares of model m, format f, k=4: rhos[share][coverage] a mean rho (the 12 variants set so
    that six sit 0.01 above and six 0.01 below it), costs[share][coverage] the cost; the extrapolated points carry s."""
    pts = {}
    for pct in rhos:
        for cov, key in [("ninth", "ninth x 3/3"), ("third", "1/3"), ("all", "all"), ("lift", "lift")]:
            if cov not in rhos[pct]:
                continue
            r = rhos[pct][cov]
            p = dict(rho={f"v{i}": r + (0.01 if i % 2 else -0.01) for i in range(12)}, cost=costs[pct][cov],
                     measured=key == "ninth x 3/3", arm=f"{model}@{fmt}x{pct}k{k}")
            if coverage:
                p["coverage"] = COV[key]
            if key in ("1/3", "all"):
                p["s"] = s
            pts[f"{model}@{fmt}x{pct}k{k}|{key}"] = p
    return pts


RHOS = {10: dict(ninth=0.70, third=0.72, all=0.73, lift=0.705), 15: dict(ninth=0.71, third=0.725, all=0.732, lift=0.715),
        20: dict(ninth=0.71, third=0.724, all=0.731, lift=0.715), 25: dict(ninth=0.709, third=0.723, all=0.730, lift=0.714)}
COSTS = {10: dict(ninth=40, third=120, all=360, lift=40), 15: dict(ninth=45, third=135, all=405, lift=45),
         20: dict(ninth=50, third=150, all=450, lift=50), 25: dict(ninth=55, third=165, all=495, lift=55)}


def test_rows_and_slopes(sr):
    pts = fake_points(RHOS, COSTS, coverage=False)
    rows = sr.share_rows(pts, "m", "f", 4)
    assert sorted(rows) == [10, 15, 20, 25]
    # EXPECTATION CHANGED 2026-11-08 (the review's § D, "two definitions of quality"): 1/(1 - mean rho), the one
    # definition the error bars, the pooled plotter and the anchor use; until then the mean over panels of 1/(1-rho)
    assert rows[10]["ninth"]["quality"] == pytest.approx(1 / (1 - 0.70))
    assert rows[10]["ninth"]["quality"] != pytest.approx(np.mean([1 / (1 - (0.70 + d)) for d in (0.01, -0.01) for _ in range(6)]), abs=1e-6)
    assert rows[10]["ninth"]["cost"] == 40
    sl = sr.share_slopes(rows)
    q = lambda pct, cov: rows[pct][cov]["quality"]
    assert sl["between_shares"]["ninth"]["10->15"] == pytest.approx(100 * (q(15, "ninth") - q(10, "ninth")) / 5)
    assert sl["third_to_all"][10] == pytest.approx(100 * (q(10, "all") - q(10, "third")) / 240)
    assert sl["lift_to_third"][10] == pytest.approx(100 * (q(10, "third") - q(10, "lift")) / 80)
    assert sl["margins"]["all"]["10->15"] == pytest.approx(sl["between_shares"]["all"]["10->15"] / sl["third_to_all"][15])
    # the stopping rule: at "all" the 10->15 step (+0.002 of rho for $45) beats 15's third-to-all slope (+0.007 of rho
    # for $270), the 15->20 step is negative, so the share stops at 15
    assert sl["stops_at"]["all"] == 15
    assert sl["stops_at"]["ninth"] == 15
    wins = sr.panel_wins(pts, "m", "f", 4, [10, 15, 20, 25], "ninth x 3/3")
    assert wins["10->15"] == 12 and wins["15->20"] == 0
    text = sr.report(rows, sl, {"ninth": wins}, "t")
    assert "| 10% to 15% |" in text and "stops beating marginal coverage: ninth 15%" in text and "margin" in text


def test_missing_arms_fail_loudly(sr):
    with pytest.raises(SystemExit):
        sr.share_rows({}, "m", "f", 4)


def test_a_missing_third_to_all_slope_stops_at_none_not_the_first_share(sr):
    """Bug class: a missing slope broke the loop and reported the first share as the stop (the review's § A10)."""
    rhos = {s: dict(r) for s, r in RHOS.items()}
    costs = {s: dict(c) for s, c in COSTS.items()}
    del rhos[15]["all"], costs[15]["all"]               # 15% has no "all" point: no third-to-all slope for 10 -> 15
    rows = sr.share_rows(fake_points(rhos, costs), "m", "f", 4)
    sl = sr.share_slopes(rows)
    assert 15 not in sl["third_to_all"]
    assert sl["stops_at"]["ninth"] is None
    assert np.isnan(sl["margins"]["ninth"]["10->15"])
    assert "none (a third-to-all slope is missing)" in sr.report(rows, sl, {}, "t")


def test_a_margin_over_a_reference_slope_that_is_not_positive_is_not_printed_as_a_ratio(sr):
    """The fifth review of 2026-11-08, § C 7 (bug class: a printed figure that means the opposite): the margin is the
    step's slope over the larger share's third-to-all slope, and with that slope negative the ratio inverted (a
    paying step printed below zero).  It is None, printed "n/a (reference slope <= 0)", and the stop rule, which
    compares the two slopes, is unchanged: the 10 -> 15 step beats 15's negative slope, so the reading goes on."""
    rhos = {s: dict(r) for s, r in RHOS.items()}
    rhos[15]["all"] = 0.72                              # below its third (0.725): a negative third-to-all slope
    rows = sr.share_rows(fake_points(rhos, COSTS), "m", "f", 4)
    sl = sr.share_slopes(rows)
    assert sl["third_to_all"][15] < 0 and sl["between_shares"]["ninth"]["10->15"] > 0
    assert sl["margins"]["ninth"]["10->15"] is None and sl["margins"]["all"]["10->15"] is None
    assert sl["margins"]["ninth"]["15->20"] == pytest.approx(sl["between_shares"]["ninth"]["15->20"] / sl["third_to_all"][20])
    assert sl["stops_at"]["ninth"] == 15
    text = sr.report(rows, sl, {}, "t", {"at s": dict(s=1.0, **sl)})
    assert text.count("n/a (reference slope <= 0)") >= 3     # the table's two coverages with it, and the spread line
    assert sr.fmt_margin(float("nan")) == "nan" and sr.fmt_margin(1.234) == "1.23"


def test_a_reading_needs_two_shares_with_both_slopes(sr):
    """Bug class: one plain arm of a labelled JSON read as a stop with no slope (the review's § A10)."""
    one = sr.share_rows(fake_points({15: RHOS[15]}, {15: COSTS[15]}), "m", "f", 4)
    with pytest.raises(SystemExit, match="two or more"):
        sr.require_reading(one, "t")
    two = sr.share_rows(fake_points({10: RHOS[10], 15: RHOS[15]}, {10: COSTS[10], 15: COSTS[15]}), "m", "f", 4)
    sr.require_reading(two, "t")


def test_a_third_dumps_base_is_the_third(sr):
    """Bug class: a figure JSON measured on a third printed its base in the "ninth" column (the review's § A10)."""
    pts = {}
    for pct, (r3, ra) in {10: (0.72, 0.73), 15: (0.725, 0.733)}.items():
        pts[f"m@fx{pct}k4|ninth x 3/3"] = dict(rho={"v": r3}, cost=100.0 + pct, coverage=1 / 3, measured=True)
        pts[f"m@fx{pct}k4|all"] = dict(rho={"v": ra}, cost=300.0 + pct, coverage=1.0, measured=False, s=1.2)
    rows = sr.share_rows(pts, "m", "f", 4)
    assert set(rows[10]) == {"third", "all"} and rows[10]["third"]["rho"] == pytest.approx(0.72)
    sr.require_reading(rows, "t")


def test_the_figure_json_is_chosen_by_content(sr, tmp_path):
    """Bug class: the JSON was chosen by modification time, so a labelled figure's single plain arm was read for --format
    rk_pn (the review's § A10)."""
    plain = fake_points(RHOS, COSTS, model="m", fmt="rk_pn")
    one_plain = fake_points({15: RHOS[15]}, {15: COSTS[15]}, model="m", fmt="rk_pn")
    labelled = fake_points(RHOS, COSTS, model="m", fmt="rk_pl")
    a, b = tmp_path / "x.json", tmp_path / "x_plain.json"
    a.write_text(json.dumps({"result": {"points": {**labelled, **one_plain}}}))
    b.write_text(json.dumps({"result": {"points": plain}}))
    assert sr.pick_figure_json([a, b], "m", "rk_pn", 4, [10, 15, 20, 25]) == b
    assert sr.pick_figure_json([a, b], "m", "rk_pl", 4, [10, 15, 20, 25]) == a
    b.write_text(json.dumps({"result": {"points": {**plain, **labelled}}}))
    with pytest.raises(SystemExit, match="--figure_json"):            # both hold the labelled arms
        sr.pick_figure_json([a, b], "m", "rk_pl", 4, [10, 15, 20, 25])
    with pytest.raises(SystemExit, match="--figure_json"):            # none holds rk_pa
        sr.pick_figure_json([a, b], "m", "rk_pa", 4, [10, 15, 20, 25])


def test_the_stop_under_the_s_spread(sr):
    """The extrapolated points recomputed at another s: rho_g (1 + s' g) with g from the point's own s; the measured
    and lifted points unchanged; s' = s gives the points back."""
    pts = fake_points(RHOS, COSTS, s=1.2)
    same = sr.rescaled_points(pts, "m", "f", 4, [10, 15, 20, 25], 1.2)
    assert all(same[k]["rho"] == pytest.approx(pts[k]["rho"]) for k in pts)
    hi = sr.rescaled_points(pts, "m", "f", 4, [10, 15, 20, 25], 2.4)
    for vk, r in pts["m@fx10k4|all"]["rho"].items():
        rg = pts["m@fx10k4|lift"]["rho"][vk]
        assert hi["m@fx10k4|all"]["rho"][vk] == pytest.approx(rg * (1 + 2 * (r / rg - 1)))
    assert hi["m@fx10k4|ninth x 3/3"] is pts["m@fx10k4|ninth x 3/3"] and hi["m@fx10k4|lift"] is pts["m@fx10k4|lift"]
    check = {"per_judge": {"a": {"s": 0.94}, "b": {"s": 1.30}, "c": {"s": 1.19}}}
    assert sr.s_spread(check) == (0.94, 1.30) and sr.s_spread({}) is None


def test_main_on_a_file(sr, tmp_path, capsys):
    pts = fake_points(RHOS, COSTS, model="claude-haiku-5-5", fmt="rk_pl")
    check = {"per_judge": {"a": {"s": 0.94}, "b": {"s": 1.30}}}
    f = tmp_path / "judge_response_pareto_61_haiku.json"
    f.write_text(json.dumps({"result": {"points": pts, "extrapolation_check": check}}))
    out = tmp_path / "rate.json"
    assert sr.main(["--judge", "haiku", "--format", "rk_pl", "--k", "4", "--output_dir", str(tmp_path), "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "at the smallest s, 0.94" in text and "at the largest s, 1.30" in text
    rec = json.loads(out.read_text())["result"]
    assert rec["schema_version"] == 2 and rec["figure_json_choice"] == "by content" and rec["s_spread"] == [0.94, 1.30]
