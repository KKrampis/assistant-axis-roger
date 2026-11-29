"""--judge mix of scripts/judge_response_pareto.py (2026-11-06): the settled-design dump's round trip, the split arms
(every share once, costs that add to one judge's worth, a style for every family) and the averaging of a split's
shifts; since 2026-11-08 (the code review of that day) the Gemini cost model of both modes, the cost profile, the
golden subsample's windows, arm_points end to end, the calibration's stamp and Data's guards.  Pure functions and
small synthetic cells in a temporary directory: no projections, no network."""
from __future__ import annotations

import gzip
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def jrp():
    spec = importlib.util.spec_from_file_location("judge_response_pareto", REPO / "scripts" / "judge_response_pareto.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fake_loaded(jrp):
    """{judge: (record, items by axis, cost parts)} as load_settled returns, for the four judges on two axes."""
    axes = ["a_vs_b", "c_vs_d"]
    loaded = {}
    for i, j in enumerate(jrp.MIX_JUDGES):
        items = {ax: {(f"e{n}", p, q): float((n * 7 + p + q + i) % 100) for n in range(5) for p in range(2) for q in range(3)}
                 for ax in axes}
        rec = {"judge": j, "model": f"model-{j}", "name": j, "arm": f"model-{j}@x", "label": j,
               "family": f"{jrp.MIX_SHORT[j]} alone, settled design"}
        loaded[j] = (rec, items, [(0.2, (10.0, 0.0)), (0.8, (4.0, 1.0))])
    return loaded


def test_dump_and_load_round_trip(jrp, tmp_path):
    loaded = fake_loaded(jrp)
    rec, items, cp = loaded["luna"]
    arm = dict(key=rec["arm"], label=rec["label"], family=rec["family"], cost_parts=cp)
    path = tmp_path / "settled61" / "luna.json.gz"
    jrp.dump_settled(path, "luna", rec["model"], rec["name"], arm, items, inputs=[], extra={"left_out": {"a_vs_b": 3}})
    rec2, items2, cp2 = jrp.load_settled(path)
    assert items2 == items and cp2 == cp
    assert rec2["arm"] == rec["arm"] and rec2["left_out"] == {"a_vs_b": 3}
    assert all(isinstance(k, tuple) and len(k) == 3 for ax in items2.values() for k in ax)


def test_mix_arms_shape_costs_and_styles(jrp):
    loaded = fake_loaded(jrp)
    arms = jrp.mix_arms(loaded)
    singles = [a for a in arms if a["key"].endswith("@settled")]
    splits = [a for a in arms if "@split" in a["key"]]
    assert len(singles) == 4 and len(splits) == 4 * 3 + 1 * 4       # four triples x 3 shifts, the quad x 4
    for a in splits:
        J = len(a["members"])
        assert sorted(share for _, _, share in a["members"]) == [("g", J, i) for i in range(J)]   # every share once
        assert abs(sum(f for f, _ in a["cost_parts"]) - 1.0) < 1e-9     # the shares' costs add to one judge's worth
    assert len({a["key"] for a in arms}) == len(arms)
    for a in arms:
        assert a["family"] in jrp.FAMILY_STYLE          # drawn with its own style, not rewritten as Luna's


def test_merge_shifts_averages_the_split_arms(jrp):
    vkeys = ["v1", "v2"]
    pts = {}
    for s, (r1, r2) in enumerate([(0.70, 0.80), (0.72, 0.84), (0.74, 0.82)]):
        pts[f"m1+m2+m3@split{s}|ninth x 3/3"] = dict(arm=f"m1+m2+m3@split{s}", label="L", family="F", coverage=1 / 9, m=3,
                                                   figures=["mix61"], measured=True, cost=100.0, rho={"v1": r1, "v2": r2},
                                                   per_axis={"v1": [r1 - 0.1, r1 + 0.1], "v2": [r2, r2]})
    pts["m1@settled|ninth x 3/3"] = dict(arm="m1@settled", rho={"v1": 0.5, "v2": 0.6}, cost=1.0, measured=True)
    merged = jrp.merge_shifts(pts, vkeys)
    assert set(merged) == {"m1+m2+m3@split|ninth x 3/3", "m1@settled|ninth x 3/3"}
    p = merged["m1+m2+m3@split|ninth x 3/3"]
    assert p["arm"] == "m1+m2+m3@split" and p["shifts"] == 3
    assert p["rho"] == pytest.approx({"v1": 0.72, "v2": 0.82})
    assert p["rho_shift_sd"]["v1"] == pytest.approx(np.std([0.70, 0.72, 0.74]))
    assert p["cost"] == 100.0
    assert p["per_axis"]["v1"] == pytest.approx([0.62, 0.82]) and p["per_axis"]["v2"] == pytest.approx([0.82, 0.82])
    assert merged["m1@settled|ninth x 3/3"]["rho"] == {"v1": 0.5, "v2": 0.6}


def test_penalty_law(jrp):
    """The question-cut penalty follows the (1/c - 1) law anchored at the measured gap at a ninth and zero at the third:
    delta9 at 1/9, four times it at 1/27, a quarter of it at 2/9, nothing at a third or above."""
    assert jrp.penalty(0.009, 1 / 9) == pytest.approx(0.009)
    assert jrp.penalty(0.009, 1 / 27) == pytest.approx(0.036)
    assert jrp.penalty(0.009, 2 / 9) == pytest.approx(0.009 * 1.5 / 6)
    assert jrp.penalty(0.009, 1 / 3) == 0.0 and jrp.penalty(0.009, 1.0) == 0.0


def test_arm_calibration_takes_the_arm_axes_and_the_pooled_fallback(jrp):
    """A judge with its own calibration contributes its per-axis penalty over the arm's axes (a missing axis at its mean);
    a judge without takes the pooled values; a mix arm averages its judges."""
    check = {"per_judge": {"m1": dict(judge="luna", delta9=0.010, delta9_by_axis={"a": 0.004, "b": 0.016}, ratio=1.01, s=1.2)},
             "pooled": dict(judge="pooled", delta9=0.007, delta9_by_axis={"a": 0.003, "b": 0.011}, ratio=1.02, s=1.0)}
    own = jrp.arm_calibration(check, ["m1"], ["a", "b"])
    assert own["delta9"] == pytest.approx(0.010) and own["s"] == 1.2 and own["judges"] == ["luna"]
    assert jrp.arm_calibration(check, ["m1"], ["a", "zz"])["delta9"] == pytest.approx((0.004 + 0.010) / 2)
    other = jrp.arm_calibration(check, ["m2"], ["a"])
    assert other["delta9"] == pytest.approx(0.003) and other["s"] == 1.0 and other["judges"] == ["pooled"]
    mix = jrp.arm_calibration(check, ["m1", "m2", "m1"], ["b"])
    assert mix["delta9"] == pytest.approx((0.016 + 0.011) / 2) and mix["s"] == pytest.approx(1.1) and mix["judges"] == ["luna", "pooled"]


def test_two_part_extrapolation_arithmetic(jrp):
    """From a cut ninth at rho 0.70 with split-half reliability 0.96: the lifted base is rho + delta9, its reliability
    R x ratio, and the coverage M x gains s x (sqrt(RM / R_g) - 1) of the lifted rho; from a third nothing is lifted."""
    import math
    cal = dict(delta9=0.008, ratio=1.0125, s=1.2)
    R, rho = 0.96, 0.70
    lift = jrp.penalty(cal["delta9"], 1 / 9)
    R_g = R * cal["ratio"]
    RM = 3 * R_g / (1 + 2 * R_g)
    expected_third = (rho + lift) * (1 + cal["s"] * (math.sqrt(RM / R_g) - 1))
    # the same arithmetic as arm_points, written out
    assert lift == pytest.approx(0.008) and expected_third > rho + lift
    assert jrp.penalty(cal["delta9"], 1 / 3) == 0.0


def test_subsample_by_question_share_is_the_split_part(jrp):
    """A ("q", 9, 0) share keeps exactly the questions with (q + entity rank) % 9 == 0 and the whole fraction (m = K):
    the third dump's part 0, which the calibration reads as the cut ninth (2026-11-07)."""
    rank = {"e0": 0, "e1": 4}
    qabs = {q: 3 * q for q in range(27)}
    items = {(n, p, q): float(q) for n in rank for p in range(2) for q in range(27)}
    items[("dup", 0, 0)] = 1.0                               # an entity without a rank (a collision name) is dropped
    part0 = jrp.subsample(items, rank, qabs, jrp.FRACTION_K, 0, ("q", 9, 0))
    assert set(part0) == {k for k in items if k[0] in rank and (k[2] + rank[k[0]]) % 9 == 0}
    assert {k[2] for k in part0 if k[0] == "e0"} == {0, 9, 18} and {k[2] for k in part0 if k[0] == "e1"} == {5, 14, 23}
    assert all(part0[k] == items[k] for k in part0)


# ---------------------------------------------------------------------------------------------------------------
# The code review of 2026-11-08 (reports/judge_pareto/code_review_2026-11-08.md): § A9, § A10, § D and its test list.

def write_cell(E, axis, model, label, usage, n_items, **prov):
    d = E / f"{axis}_tier_eval" / f"{model}{label}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "usage.json").write_text(json.dumps(usage))
    (d / "scores_responses.json").write_text(json.dumps({"_provenance": dict(n_items=n_items, **prov), "items": {}}))
    return d


class CellsOnly:
    """What per_call_profile reads of a Data: the axes, the experiments dir, a cell's usage."""

    def __init__(self, E, axes):
        self.E, self.axes, self.read = E, axes, []

    def usage(self, axis, model, label):
        p = self.E / f"{axis}_tier_eval" / f"{model}{label}" / "usage.json"
        return json.load(open(p)) if p.exists() else None


def gemini_usage(pt=12_000_000, write=0, hours=0.0, out=230_000, calls=1400, read=11_000_000):
    e = {"model": "gemini-3.1-flash-lite:flex", "prompt_tokens": pt, "completion_tokens": out, "n_calls": calls,
         "cache_read_tokens": read}
    if write:
        e["cache_write_tokens"] = write
    if hours:
        e["cache_storage_token_hours"] = hours
    # a real-time re-ask record ahead of the Flex one, with no calls (as on the explicit cells on disk)
    return {"per_model": {"gemini-3.1-flash-lite": {"model": "gemini-3.1-flash-lite", "prompt_tokens": 1411,
                                                    "completion_tokens": 28, "n_calls": 0, "cache_read_tokens": 1351},
                          "gemini-3.1-flash-lite:flex": e}}


@pytest.mark.parametrize("write,hours,multi", [(0, 0.0, None), (190_866, 1004.25, None), (190_866, 1004.25, 61)])
def test_the_two_modes_price_one_gemini_cell_alike(jrp, tmp_path, write, hours, multi):
    """§ A9: one explicit-cache cost model in both figure modes.  The twelve-axis path (per_call_profile + judge_costs)
    and the 61-axis path (measured_unit) price the same cell alike; the once term is the recorded creation and storage
    (x the group size for a member cell), or one creation of the prefix per batch for a cell that recorded none."""
    E = tmp_path
    axes = [SimpleNamespace(axis_dir="a_vs_b"), SimpleNamespace(axis_dir="c_vs_d")]
    prov = {"multi_axis": [f"x{i}" for i in range(multi)]} if multi else {}
    usage = gemini_usage(write=write, hours=hours)
    for a in axes:                       # the same cell on both axes (the twelve-axis profile skips the first)
        write_cell(E, a.axis_dir, jrp.GEMINI, "@lab", usage, 27_000, **prov)
    shim = CellsOnly(E, axes)
    twelve = jrp.judge_costs(jrp.per_call_profile(shim, jrp.GEMINI, lambda i: "@lab"), jrp.GEMINI)
    profile = jrp.per_call_profile(shim, jrp.GEMINI, lambda i: "@lab", skip_first=False)
    once_profile = jrp.prefix_once_per_item(profile, jrp.GEMINI)
    sixty_one = jrp.measured_unit(E, axes, jrp.GEMINI, lambda i, a: "@lab", jrp.GEMINI_CACHE_READ, once_profile)
    assert sixty_one == pytest.approx(twelve, rel=1e-9)
    create = jrp.PRICES[jrp.GEMINI]["once"]
    group = multi or 1
    if write:
        want = group * (write * create + hours * 0.5) / 1e6 / 27_000       # storage at the batch tier's $0.50 an hour
        assert sixty_one[1] == pytest.approx(want)
    else:
        prefix = jrp.GEMINI_CACHE_READ * (12_000_000 + 1411) / 1400        # every per_model entry, the prompt less the axis
        assert sixty_one[1] == pytest.approx(prefix * create / 1e6 / (27_000 / 1400))
    # the per-axis part: the input less the recorded writes, 96% read at a tenth, the output at the batch rate
    pt = 12_000_000 + 1411 - write
    rin, rout = jrp.basis_rates(jrp.GEMINI, "batch")
    per_axis = (pt * (1 - jrp.GEMINI_CACHE_READ + jrp.GEMINI_CACHE_READ * 0.1) * rin + (230_000 + 28) * rout) / 1e6 / 27_000
    assert sixty_one[0] == pytest.approx(per_axis)
    # --cost_basis measured: the recorded tokens, and the recorded caches only
    measured = jrp.measured_unit(E, axes, jrp.GEMINI, lambda i, a: "@lab", None, once_profile)
    assert measured[1] == pytest.approx(sixty_one[1] if write else 0.0)


def test_the_gemini_once_price_is_the_creation_not_an_hour(jrp):
    """§ A9: PRICES[GEMINI]["once"] is the batch tier's input rate x judge_pricing's write factor (no hour of storage)."""
    from assistant_axis.judge_pricing import cache_rate_factors
    rin = jrp.basis_rates(jrp.GEMINI, "batch")[0]
    assert jrp.PRICES[jrp.GEMINI]["once"] == pytest.approx(rin * cache_rate_factors(jrp.GEMINI)[0]) == pytest.approx(0.125)
    assert jrp.PRICES[jrp.GEMINI]["read"] == pytest.approx(0.0125) and jrp.PRICES[jrp.GEMINI]["inp"] == pytest.approx(0.125)
    assert "an hour" not in jrp.GEMINI_COST_TEXT and "created once per batch" in jrp.GEMINI_COST_TEXT


def test_per_call_profile_reads_every_per_model_entry(jrp, tmp_path):
    """§ D: the profile read the first per_model entry alone (here a real-time record with no calls: a division by
    zero, or another run's tokens)."""
    axes = [SimpleNamespace(axis_dir=f"a{i}_vs_b{i}") for i in range(3)]
    for a in axes:
        write_cell(tmp_path, a.axis_dir, jrp.LUNA, "@lab", {"per_model": {
            "gpt-5.6-luna": {"prompt_tokens": 100, "completion_tokens": 10, "n_calls": 0, "cache_read_tokens": 50},
            "gpt-5.6-luna:flex": {"prompt_tokens": 1000, "completion_tokens": 100, "n_calls": 10, "cache_read_tokens": 800}}}, 200)
    prof = jrp.per_call_profile(CellsOnly(tmp_path, axes), jrp.LUNA, lambda i: "@lab")
    assert prof == pytest.approx({"prefix": 85.0, "rest": 25.0, "out": 11.0, "items_per_call": 20.0})


def test_measured_unit_names_the_axes_it_skips(jrp, tmp_path, capsys):
    """§ D: an axis without a usage.json was left out of the cost mean without a word."""
    axes = [SimpleNamespace(axis_dir="a_vs_b"), SimpleNamespace(axis_dir="c_vs_d")]
    usage = {"per_model": {"gpt-5.6-luna:flex": {"model": "gpt-5.6-luna:flex", "prompt_tokens": 1_000_000,
                                                 "completion_tokens": 0, "n_calls": 10}}}
    write_cell(tmp_path, "a_vs_b", jrp.LUNA, "@lab", usage, 100)
    per, once = jrp.measured_unit(tmp_path, axes, jrp.LUNA, lambda i, a: "@lab")
    assert per == pytest.approx(0.10 / 100) and once == 0.0
    assert "c_vs_d" in capsys.readouterr().err


def test_a_live_haiku_cell_is_priced_at_its_twins_writes_and_reads(jrp, tmp_path):
    """The review's D12: a Haiku cell judged in real time was repriced at its batch twin's read share with no writes,
    where the twins wrote 4-15% at 1.25x."""
    axes = [SimpleNamespace(axis_dir="a_vs_b")]
    live = {"per_model": {"claude-haiku-5-5": {"prompt_tokens": 1_000_000, "completion_tokens": 0, "n_calls": 10,
                                               "cache_read_tokens": 460_000, "cache_write_tokens": 400_000}}}
    twin = {"per_model": {"claude-haiku-5-5:batch": {"prompt_tokens": 1_000_000, "completion_tokens": 0, "n_calls": 10,
                                                     "cache_read_tokens": 800_000, "cache_write_tokens": 100_000}}}
    write_cell(tmp_path, "a_vs_b", jrp.HAIKU, "@rk_pln20_s9p0g61_k6", live, 1000)
    write_cell(tmp_path, "a_vs_b", jrp.HAIKU, "@rk_pnn20_s9p0g61_k6", twin, 1000)
    per, _ = jrp.measured_unit(tmp_path, axes, jrp.HAIKU, lambda i, a: "@rk_pln20_s9p0g61_k6")
    rin = jrp.basis_rates(jrp.HAIKU, "batch")[0]
    assert per == pytest.approx(1_000_000 * (0.1 + 0.1 * 1.25 + 0.8 * 0.1) * rin / 1e6 / 1000)


def test_share_step_is_the_shares_question_modulus(jrp):
    """§ D, unequal split halves: the third's arms (and the mix and Jev's shape on the third) alternate halves along
    questions 3 apart, as the calibration does; 9 grouped three questions a block."""
    assert [jrp.share_step(b) for b in (1.0, 1 / 3, 1 / 9, 2 / 27, 1 / 27)] == [1, 3, 9, 27, 27]
    for j in ("luna3", "haiku3", "gemini3"):
        assert jrp.JUDGES_61[j]["step"] == 3 == jrp.share_step(jrp.JUDGES_61[j]["base"])
    for j in ("luna", "haiku", "gemini", "gemini27", "luna_all6"):
        assert jrp.JUDGES_61[j]["step"] == jrp.share_step(jrp.JUDGES_61[j]["base"])


def test_the_settled_dump_is_written_before_the_calibration_is_read(jrp):
    """§ A10: main61 (and main_jev61 for the Jev third) calibrated before writing the <judge>3 dump, so a design changed
    at the third was drawn under the previous dump's calibration.  A source-order check of the two functions."""
    import inspect
    for fn in (jrp.main61, jrp.main_jev61):
        src = inspect.getsource(fn)
        assert src.index("dump_settled(") < src.index("extrapolation_check(args, E)")


def test_the_mix_records_its_blend_weights_by_name(jrp):
    """§ C6: the mix's "table weights" are Luna 4 and every other judge 3 (Jev too: no response-mode row)."""
    model_of = {"luna": jrp.LUNA, "haiku": jrp.HAIKU, "gemini": jrp.GEMINI, "jev": jrp.JEV}
    w = jrp.mix_blend_weights(model_of)
    assert w == {"luna": 4.0, "haiku": 3.0, "gemini": 3.0, "jev": 3.0}
    assert jrp.mix_blend_weights(model_of, "equal") == {j: 1.0 for j in model_of}
    assert jrp.blend_weights_text(w).startswith("Luna 4 : Haiku 3 : Gemini 3 : Jev 3")


# --- subsample's golden branch ---------------------------------------------------------------------------------

def golden_items(n_q=60):
    rank = {"e0": 0, "e1": 1, "e2": 2}
    qabs = {q: 3 * q for q in range(n_q)}                 # q = 0 is the absolute question 0: point 0 at instruction 0
    items = {(n, p, q): float(p + q) for n in rank for p in range(5) for q in range(n_q)}
    return items, rank, qabs


@pytest.mark.parametrize("J", [2, 3, 4, 27])
def test_golden_shares_partition_the_items(jrp, J):
    items, rank, qabs = golden_items()
    parts = [set(jrp.subsample(items, rank, qabs, jrp.FRACTION_K, 0, ("g", J, s))) for s in range(J)]
    assert sum(len(p) for p in parts) == len(items) and set().union(*parts) == set(items)
    for s, part in enumerate(parts):                      # and each is the cell tool's golden_part
        assert all(jrp.ev.golden_part(qabs[q], p, J) == s for (_, p, q) in part)


@pytest.mark.parametrize("share", [None, ("g", 3, 0), ("g", 4, 2)])
@pytest.mark.parametrize("K", [3, 9])
def test_the_rotation_windows_partition_a_share(jrp, share, K):
    """§ D (the review's R1 F9): the K rotations of the fraction m/K hold every item of the share exactly m times; the
    point 0 (absolute question 0, instruction 0) was in two windows of m = 1."""
    items, rank, qabs = golden_items()
    whole = set(jrp.subsample(items, rank, qabs, K, 0, share, K))
    for m in (1, 2):
        count = {k: 0 for k in whole}
        for r in range(K):
            sel = jrp.subsample(items, rank, qabs, m, r, share, K)
            assert set(sel) <= whole
            for k in sel:
                count[k] += 1
        assert set(count.values()) == {m}
    if share in (None, ("g", 3, 0)):
        assert ("e0", 0, 0) in whole                          # the point 0 is in this share


# --- arm_points end to end ---------------------------------------------------------------------------------------

def arm_fixture(n_e=30, n_q=45, seed=5):
    rng = np.random.default_rng(seed)
    names = [f"e{i}" for i in range(n_e)]
    rank = {n: i for i, n in enumerate(names)}
    qabs = {q: 3 * q + 1 for q in range(n_q)}
    effect = {n: float(rng.normal()) for n in names}
    axes = [SimpleNamespace(axis_dir=f"ax{i}") for i in range(2)]
    items = {a.axis_dir: {(n, p, q): 50 + 10 * effect[n] + float(rng.normal(0, 15)) for n in names for p in range(5) for q in range(n_q)}
             for a in axes}
    proj = {"v1": {n: effect[n] + float(rng.normal(0, 0.3)) for n in names}, "v2": {n: effect[n] for n in names}}
    from scipy.stats import spearmanr
    rho_of = lambda scores, ax: {vk: float(spearmanr([scores[n] for n in sorted(scores)], [pv[n] for n in sorted(scores)])[0])
                                 for vk, pv in proj.items()}
    return SimpleNamespace(axes=axes, rank=rank, qabs=qabs), items, rho_of, ["v1", "v2"]


def check_of(delta9=0.008, ratio=1.02, s=1.2):
    c = dict(judge="luna", delta9=delta9, delta9_by_axis={"ax0": delta9, "ax1": delta9}, ratio=ratio, s=s)
    return {"per_judge": {"m": c}, "pooled": dict(c, judge="pooled")}


def manual_reliability(jrp, data, items, step):
    rel = []
    for ax in data.axes:
        halves = [jrp.means({k: v for k, v in items[ax.axis_dir].items() if (k[2] // step) % 2 == h}) for h in (0, 1)]
        common = sorted(set(halves[0]) & set(halves[1]))
        r = np.corrcoef([halves[0][n] for n in common], [halves[1][n] for n in common])[0, 1]
        rel.append(2 * r / (1 + r))
    return float(np.mean(rel))


@pytest.mark.parametrize("base", [1 / 9, 1 / 3])
def test_arm_points_end_to_end(jrp, base):
    """The review's test list: arm_points itself (the "two-part arithmetic" test re-derived the formula): the lift point
    only when the lift is positive, at the base's cost; the golden-over-cut ratio only below a third; the split halves by
    the step's parity; the extrapolated rho from the lifted base by Spearman-Brown, scaled by s."""
    data, items, rho_of, vkeys = arm_fixture()
    arm = dict(key="m@k1", label="L", family="F", members=[("j", items, None)], cost_parts=[(1.0, (2e-6, 3e-6))], figures=["x"])
    cal = check_of()
    step = jrp.share_step(base)
    pts = jrp.arm_points([arm], data, {"j": "m"}, rho_of, vkeys, cal, base=base, step=step)
    b = pts["m@k1|ninth x 3/3"]
    R = manual_reliability(jrp, data, items, step)
    ext = pts["m@k1|all"]
    assert ext["reliability_cut"] == pytest.approx(R)
    assert manual_reliability(jrp, data, items, 9 if step == 3 else 3) != pytest.approx(R)     # the step matters
    lift = jrp.penalty(cal["per_judge"]["m"]["delta9"], base)
    if base < 1 / 3:
        assert ext["reliability"] == pytest.approx(min(R * 1.02, 0.9999))
        assert lift > 0 and pts["m@k1|lift"]["rho"] == pytest.approx({vk: b["rho"][vk] + lift for vk in vkeys})
        assert pts["m@k1|lift"]["cost"] == b["cost"] and pts["m@k1|lift"]["lifted"]
        assert {"m@k1|1/3", "m@k1|all"} <= set(pts)
    else:
        assert ext["reliability"] == pytest.approx(R)                # no ratio at a third
        assert "m@k1|lift" not in pts and "m@k1|1/3" not in pts
    R_g = ext["reliability"]
    M = 1.0 / base
    RM = M * R_g / (1 + (M - 1) * R_g)
    assert ext["rho"] == pytest.approx({vk: (b["rho"][vk] + lift) * (1 + 1.2 * (math.sqrt(RM / R_g) - 1)) for vk in vkeys})
    assert ext["cost"] == pytest.approx(jrp.full_run_cost([(1.0, (2e-6, 3e-6))]))
    assert b["cost"] == pytest.approx(jrp.full_run_cost([(base, (2e-6, 3e-6))]))


def test_arm_points_no_lift_without_a_penalty_and_the_cap(jrp):
    data, items, rho_of, vkeys = arm_fixture()
    arm = dict(key="m@k1", label="L", family="F", members=[("j", items, None)], cost_parts=[(1.0, (2e-6, 0.0))], figures=["x"])
    pts = jrp.arm_points([arm], data, {"j": "m"}, rho_of, vkeys, check_of(delta9=0.0), base=1 / 9, step=9)
    assert "m@k1|lift" not in pts and pts["m@k1|all"]["lift"] == 0.0
    capped = jrp.arm_points([arm], data, {"j": "m"}, rho_of, vkeys, check_of(ratio=10.0), base=1 / 9, step=9)
    assert capped["m@k1|all"]["reliability"] == 0.9999


# --- two_part_calibration's stamp ----------------------------------------------------------------------------------

def test_the_calibration_stamp_is_the_items_not_the_gzip_size(jrp, tmp_path, monkeypatch):
    """§ A10: the cache was keyed by the dump's gzip size, which an identical rerun can change and a changed dump can
    keep.  Now the items' digest: equal across rewrites of the same items, different for other items; a matching cache
    is used without building anything, a stale one (or one stamped the old way) recalibrates."""
    E = tmp_path / "E"
    arm = dict(key="m@x", label="L", family="F", cost_parts=[(1.0, (1e-6, 0.0))])
    path = jrp.settled_path(E, "luna3")
    jrp.dump_settled(path, "luna", jrp.LUNA, "Luna", arm, {"a_vs_b": {("e0", 0, 1): 10.0, ("e1", 2, 3): 21.0}}, inputs=[])
    first = jrp.calibration_stamp({"luna": path})
    path.write_bytes(gzip.compress(gzip.decompress(path.read_bytes()), mtime=12345))   # the same items, other gzip bytes
    assert jrp.calibration_stamp({"luna": path}) == first
    jrp.dump_settled(path, "luna", jrp.LUNA, "Luna", arm, {"a_vs_b": {("e0", 0, 1): 12.0, ("e1", 2, 3): 21.0}}, inputs=[])
    assert jrp.calibration_stamp({"luna": path}) != first
    cache = tmp_path / "out" / jrp.CALIBRATION_FILE
    cache.parent.mkdir()
    saved = {"per_judge": {jrp.LUNA: {"judge": "luna", "delta9": 0.007, "s": 1.19}}, "stamp": jrp.calibration_stamp({"luna": path})}
    cache.write_text(json.dumps({"result": saved}))

    def refuse(*a, **k):
        raise RuntimeError("recalibrating")
    monkeypatch.setattr(jrp, "Data", refuse)
    args = SimpleNamespace(recalibrate=False, data_dir=str(tmp_path), instructions_dir=str(tmp_path), cache_dir=str(tmp_path))
    assert jrp.two_part_calibration(args, E, cache)["stamp"] == saved["stamp"]
    saved["stamp"] = {"luna": ["luna3.json.gz", path.stat().st_size]}       # a cache stamped the old way (by size)
    cache.write_text(json.dumps({"result": saved}))
    with pytest.raises(RuntimeError, match="recalibrating"):
        jrp.two_part_calibration(args, E, cache)


# --- Data: unions, the corpus pin, the responses tree -------------------------------------------------------------

def bare_data(jrp, E, rank):
    d = jrp.Data.__new__(jrp.Data)
    d.E, d.rank, d.read = E, rank, []
    return d


def write_scores(E, axis, model, label, keys):
    d = E / f"{axis}_tier_eval" / f"{model}{label}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "scores_responses.json").write_text(json.dumps({"items": {k: 50.0 + i for i, k in enumerate(keys)}}))


def test_a_union_label_with_overlapping_parts_is_an_error(jrp, tmp_path):
    """The review's test list: Data.cell's union overwrote one part's item with another's in silence."""
    d = bare_data(jrp, tmp_path, {"e0": 0, "e1": 1})
    write_scores(tmp_path, "a_vs_b", "m", "@p0", ["e0|T|p0q0", "e1|T|p0q1"])
    write_scores(tmp_path, "a_vs_b", "m", "@p1", ["e0|T|p0q2", "e1|T|p1q1"])
    write_scores(tmp_path, "a_vs_b", "m", "@p2", ["e1|T|p0q1"])                # overlaps @p0
    u = d.cell("a_vs_b", "m", "@p0|@p1")
    assert set(u) == {("e0", 0, 0), ("e1", 0, 1), ("e0", 0, 2), ("e1", 1, 1)}
    with pytest.raises(SystemExit, match="overlap on 1 items"):
        d.cell("a_vs_b", "m", "@p0|@p2")
    # an unranked name (a collision name, dropped by every reader) is not an error
    write_scores(tmp_path, "a_vs_b", "m", "@p3", ["patient|R|p0q0"])
    write_scores(tmp_path, "a_vs_b", "m", "@p4", ["patient|R|p0q0"])
    assert ("patient", 0, 0) in d.cell("a_vs_b", "m", "@p3|@p4")


def test_a_missing_corpus_pin_names_the_commit(jrp, tmp_path):
    """§ A10: the default was a /tmp path macOS empties; inside the repository now, and a missing one says how to make it."""
    assert str(jrp.DEFAULT_INSTRUCTIONS_DIR).startswith(str(jrp.REPO)) and "/tmp/" not in str(jrp.DEFAULT_INSTRUCTIONS_DIR)
    with pytest.raises(SystemExit, match="1448a84c"):
        jrp.check_instructions_dir(tmp_path / "nowhere")
    for kind in ("traits", "roles"):
        (tmp_path / "data" / kind / "instructions").mkdir(parents=True)
        (tmp_path / "data" / kind / "instructions" / "x.json").write_text("{}")
    assert jrp.check_instructions_dir(tmp_path / "data") == tmp_path / "data"


@pytest.mark.parametrize("responses", [None, "elsewhere"])
def test_the_responses_tree_follows_data_dir(jrp, tmp_path, monkeypatch, responses):
    """§ A10: the plotter read the May responses tree whatever --data_dir said; now --responses_dir, else --data_dir."""
    for kind in ("traits", "roles"):
        (tmp_path / "inst" / kind / "instructions").mkdir(parents=True)
        (tmp_path / "inst" / kind / "instructions" / "x.json").write_text("{}")
    axes_file = tmp_path / "axes.tsv"
    axes_file.write_text("")
    monkeypatch.setattr(jrp.rob, "read_axes_tsv", lambda p: [])
    monkeypatch.setattr(jrp.ev, "jobs_from_axes_file", lambda f, E: [])
    monkeypatch.setattr(jrp.ev, "group_jobs", lambda jobs, n, E: [SimpleNamespace(entities=[])])
    monkeypatch.setattr(jrp.ev, "load_axis", lambda job, inst: job)
    monkeypatch.setattr(jrp.rob, "vector_kinds", lambda d: {})
    monkeypatch.setattr(jrp.ev, "RESPONSES_DIR", None)
    jrp.Data(tmp_path, axes_file, tmp_path / "tree", tmp_path / "inst", tmp_path / responses if responses else None)
    assert jrp.ev.RESPONSES_DIR == (tmp_path / responses if responses else tmp_path / "tree")
