"""scripts/judge_response_error_bars.py (2026-11-07): the pure pieces.  The vectorised blended means and Spearman
match the figure's path (judge_response_pareto.means + blend, judge_tier_robustness.cell_rho) on fake items; question
weights, a ninth, an instruction drop and rejudging noise act on the right items; the rejudge sd estimator recovers a
known noise.  Since 2026-11-08 (the code review's § A10 and § C2): every draw paired across arms, the pre-specified
reference, the selection table on a known answer, the input checks, NaN printed as NaN.  No cells, no projections, no
network."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def eb():
    return _load("judge_response_error_bars")


@pytest.fixture(scope="module")
def jrp():
    return _load("judge_response_pareto")


def fake_axis(rng, n_entities=24, n_p=3, n_q=12):
    """Two judges' items on one axis (every entity, instruction and question), entity names e0.., ranks, a projection."""
    names = [f"e{n}" for n in range(n_entities)]
    rank = {n: i for i, n in enumerate(names)}
    items = {j: {(n, p, q): float(rng.integers(0, 101)) for n in names for p in range(n_p) for q in range(n_q)} for j in ("ja", "jb")}
    proj = {n: float(rng.normal()) for n in names}
    return names, rank, items, proj


def arrays_of(eb, items_by_judge, ent_index, rank, share_of=None):
    q_index = {q: i for i, q in enumerate(sorted({q for it in items_by_judge.values() for (_, _, q) in it}))}
    members = []
    for j, it in items_by_judge.items():
        item_index = {k: i for i, k in enumerate(it)}
        sel = it if share_of is None else {k: v for k, v in it.items() if share_of(j, k)}
        members.append(dict(judge=j, model=f"model-{j}", **eb.member_arrays(sel, ent_index, q_index, rank, item_index)))
    return members, q_index


def test_blended_means_match_the_figure_path(eb, jrp):
    rng = np.random.default_rng(1)
    names, rank, items, proj = fake_axis(rng)
    ent_index = {n: i for i, n in enumerate(names)}
    # a golden-like split: judge a takes the even questions, judge b the odd ones
    members, _ = arrays_of(eb, items, ent_index, rank, share_of=lambda j, k: (k[2] % 2 == 0) == (j == "ja"))
    weights = {"model-ja": 0.4, "model-jb": 0.6}
    m = eb.blended_means(members, weights, len(names))
    parts = {"model-ja": jrp.means({k: v for k, v in items["ja"].items() if k[2] % 2 == 0}),
             "model-jb": jrp.means({k: v for k, v in items["jb"].items() if k[2] % 2 == 1})}
    jrp.BLEND_WEIGHTS = weights
    try:
        expected = jrp.blend(parts)
    finally:
        jrp.BLEND_WEIGHTS = None
    assert np.allclose(m, [expected[n] for n in names])
    # and the Spearman with a projection matches scipy's on the same pairs
    pv = {"v": np.array([proj[n] for n in names])}
    from scipy.stats import spearmanr
    assert eb.spearman_each(m, pv)[0] == pytest.approx(spearmanr(m, pv["v"])[0])


def test_cell_rho_agrees_on_lifted_names(eb, jrp):
    """The script's Spearman over an entity order equals judge_tier_robustness.cell_rho over the lifted dicts the
    figure uses, poles excluded in both."""
    rng = np.random.default_rng(2)
    names, rank, items, proj = fake_axis(rng, n_entities=16)
    ent_index = {n: i for i, n in enumerate(names)}
    members, _ = arrays_of(eb, {"ja": items["ja"]}, ent_index, rank)
    m = eb.blended_means(members, {"model-ja": 1.0}, len(names))
    poles = {"e0", "e1"}
    pv = {"v": np.array([np.nan if n in poles else proj[n] for n in names])}
    lifted_scores = {f"{n}|R": float(m[i]) for i, n in enumerate(names)}
    lifted_proj = {f"{n}|R": proj[n] for n in names}
    expected, n = jrp.rob.cell_rho(lifted_scores, lifted_proj, poles)
    assert n == len(names) - 2
    assert eb.spearman_each(m, pv)[0] == pytest.approx(expected, abs=1e-12)


def test_weights_ninth_drop_and_noise_act_on_the_right_items(eb, jrp):
    rng = np.random.default_rng(3)
    names, rank, items, _ = fake_axis(rng, n_entities=9, n_p=3, n_q=9)
    ent_index = {n: i for i, n in enumerate(names)}
    members, q_index = arrays_of(eb, {"ja": items["ja"]}, ent_index, rank)
    w = {"model-ja": 1.0}
    it = items["ja"]
    # question weights: doubling question 0 and dropping question 1 is the mean over that multiset
    wq = np.ones(len(q_index)); wq[q_index[0]] = 2.0; wq[q_index[1]] = 0.0
    m = eb.blended_means(members, w, len(names), wq=wq)
    for n in names:
        vals = [v for (nn, p, q), v in it.items() if nn == n and q != 1] + [v for (nn, p, q), v in it.items() if nn == n and q == 0]
        assert m[ent_index[n]] == pytest.approx(np.mean(vals))
    # one ninth: the items with (q + rank) % 9 == 4
    m9 = eb.blended_means(members, w, len(names), ninth_part=4)
    for n in names:
        vals = [v for (nn, p, q), v in it.items() if nn == n and (q + rank[n]) % 9 == 4]
        assert m9[ent_index[n]] == pytest.approx(np.mean(vals))
    # dropping instruction 2
    md = eb.blended_means(members, w, len(names), drop_p=(2,))
    for n in names:
        assert md[ent_index[n]] == pytest.approx(np.mean([v for (nn, p, q), v in it.items() if nn == n and p != 2]))
    # rejudging noise: a constant shift of every item moves every mean by it
    eps = {"ja": np.full(len(it), 3.5)}
    assert np.allclose(eb.blended_means(members, w, len(names), eps=eps), eb.blended_means(members, w, len(names)) + 3.5)
    # a member without items for an entity leaves it to the other judges (renormalised), nan when none has it
    half = {k: v for k, v in it.items() if k[0] != "e3"}
    members2, _ = arrays_of(eb, {"ja": it, "jb": half}, ent_index, rank)
    m2 = eb.blended_means(members2, {"model-ja": 0.25, "model-jb": 0.75}, len(names))
    assert m2[ent_index["e3"]] == pytest.approx(np.mean([v for (nn, _, _), v in it.items() if nn == "e3"]))
    members3, _ = arrays_of(eb, {"jb": half}, ent_index, rank)
    assert np.isnan(eb.blended_means(members3, {"model-jb": 1.0}, len(names))[ent_index["e3"]])


def test_rejudge_sigma_recovers_a_known_noise(eb):
    rng = np.random.default_rng(4)
    keys = [(f"e{n}", p, q) for n in range(50) for p in range(4) for q in range(50)]
    base = {k: float(rng.uniform(0, 100)) for k in keys}
    a = {k: v + rng.normal(0, 6.0) for k, v in base.items()}
    b = {k: v + rng.normal(0, 6.0) + 2.0 for k, v in base.items()}       # a shift of 2 between designs
    sigma, n, shift = eb.rejudge_sigma([(a, b)])
    assert n == len(keys)
    assert sigma == pytest.approx(6.0, rel=0.03)
    assert shift == pytest.approx(2.0, abs=0.2)
    assert eb.rejudge_sigma([({}, {})])[1] == 0


# ---------------------------------------------------------------------------------------------------------------
# The code review of 2026-11-08, § A10 and § C2 (Roger: "fix up the code that generates the table to produce more
# honest output"): the pairing of every draw, the pre-specified reference, the selection table, the input checks.

def synthetic_arrays(eb, n_axes=3, seed=7):
    """An Arrays without cells or projections: two judges on n_axes axes, four arms in three families: "A" and "B"
    (judge ja alone, twice, in two families: identical arms), and "split: ja + jb" (golden-like halves by question)."""
    rng = np.random.default_rng(seed)
    A = eb.Arrays.__new__(eb.Arrays)
    names, rank, _items, _proj = fake_axis(rng)
    ent_index = {n: i for i, n in enumerate(names)}
    A.model_of = {"ja": "model-ja", "jb": "model-jb"}
    A.weights = {"model-ja": 0.5, "model-jb": 0.5}
    A.n_entities = len(names)
    A.arms = [dict(family="A"), dict(family="B"), dict(family="split: ja + jb"), dict(family="split: ja + jb")]
    A.fam_of = {"A": [0], "B": [1], "split: ja + jb": [2, 3]}
    A.fams = list(A.fam_of)
    A.axes = []
    for _ in range(n_axes):
        _, _, items, proj = fake_axis(rng)
        alone, qi = arrays_of(eb, {"ja": items["ja"]}, ent_index, rank)
        split0, _ = arrays_of(eb, items, ent_index, rank, share_of=lambda j, k: (k[2] % 2 == 0) == (j == "ja"))
        split1, _ = arrays_of(eb, items, ent_index, rank, share_of=lambda j, k: (k[2] % 2 == 1) == (j == "ja"))
        pv = {"s0_v": np.array([proj[n] for n in names]), "s6_v": np.array([proj[n] + rng.normal(0, 0.5) for n in names])}
        A.axes.append((None, pv, [alone, alone, split0, split1], {j: len(it) for j, it in items.items()}))
    A.Q = sorted(qi)
    return A


def test_question_draws_share_one_weight_vector_per_draw(eb, monkeypatch):
    """Bug class: an unpaired bootstrap (a weight vector drawn per arm) passes the old tests; here every blended_means
    call of a draw must see the same question weights, and the draws must differ."""
    A = synthetic_arrays(eb)
    seen = []
    real = eb.blended_means

    def spy(members, weights, n_entities, wq=None, **kw):
        seen.append(None if wq is None else wq.tobytes())
        return real(members, weights, n_entities, wq=wq, **kw)
    monkeypatch.setattr(eb, "blended_means", spy)
    B = 4
    D = eb.question_draws(A, np.random.default_rng(0), B)
    per_draw = len(A.arms) * len(A.axes)
    assert len(seen) == B * per_draw
    chunks = [seen[b * per_draw:(b + 1) * per_draw] for b in range(B)]
    assert all(len(set(c)) == 1 for c in chunks) and len({c[0] for c in chunks}) == B
    assert np.array_equal(D[:, 0], D[:, 1])                     # identical arms in two families: identical draws


def test_axis_and_rejudge_draws_are_paired(eb):
    """The axis bootstrap resamples the same axes for every family and every slot array; the rejudging noise is one
    draw per (judge, axis, item), shared by every arm holding the item."""
    rng = np.random.default_rng(1)
    X = rng.normal(0.7, 0.05, (3, 40))
    per_axis = {"all": X, "slot 0": X + 0.5, "shifted": np.vstack([X[0], X[0] + 0.01, X[0] + 0.02])}
    D = eb.axis_draws(per_axis, np.random.default_rng(2), 50)
    assert np.allclose(D["slot 0"] - D["all"], 0.5)
    assert np.allclose(D["shifted"][:, 1] - D["shifted"][:, 0], 0.01) and D["all"][:, 0].std() > 0
    A = synthetic_arrays(eb)
    R = eb.rejudge_draws(A, np.random.default_rng(3), 3, {"model-ja": 8.0, "model-jb": 8.0})
    assert np.array_equal(R[:, 0], R[:, 1]) and R[:, 0].std() > 0


def test_the_reference_is_pre_specified_by_default(eb):
    """The reference arm defaults to the all-four split (the prior leaning), not the best split on the same data;
    --reference best keeps the old reading, labelled as selected on the same data."""
    assert eb.parse_args([]).reference == "split: all four" == eb.REFERENCE_DEFAULT
    fams = ["split: all four", "split: a + b + c", "a alone"]
    point = np.array([0.70, 0.72, 0.75])
    assert eb.reference_index(fams, point, "split: all four") == (0, "pre-specified")
    i, choice = eb.reference_index(fams, point, "best")
    assert i == 1 and "same data" in choice                        # the best split, not the best arm
    with pytest.raises(SystemExit, match="no such arm"):
        eb.reference_index(fams, point, "split: x + y")


def test_selection_table_known_answer(eb):
    """Two splits: the first leads in 70 of 100 draws; the observed best is the first; the selection bias is the draws'
    mean of (largest - the first) = 0.3 x 0.5; the margins are corrected by it."""
    D = np.zeros((100, 3))
    D[:70, 0] = 1.0
    D[:, 1] = 0.5
    D[:, 2] = 0.2                                                   # the reference, not a candidate
    point = np.array([0.7, 0.5, 0.2])
    s = eb.selection_table(D, point, [0, 1], ref=2)
    assert s["p_best"] == {0: pytest.approx(0.7), 1: pytest.approx(0.3)}
    assert s["observed_best"] == 0 and s["runner_up"] == 1
    assert s["selection_bias"] == pytest.approx(0.15)
    assert s["margin_vs_runner_up"] == pytest.approx(0.2) and s["margin_vs_runner_up_corrected"] == pytest.approx(0.05)
    assert s["margin_vs_reference"] == pytest.approx(0.5) and s["margin_vs_reference_corrected"] == pytest.approx(0.35)
    empty = eb.selection_table(np.empty((0, 3)), point, [0, 1], ref=2)
    assert np.isnan(empty["selection_bias"]) and np.isnan(empty["p_best"][0])


def test_the_inputs_are_checked_before_any_draw(eb):
    """Bug class: a dump missing an axis raised a bare KeyError, an empty axis dropped the judge from a split's blend
    in silence, a judge without a sigma failed mid-draw."""
    rec = {"model": "m"}
    full = {"a": {("e", 0, 0): 1.0}, "b": {("e", 0, 0): 2.0}}
    eb.validate_dumps({"luna": (rec, full, [])}, ["a", "b"])
    with pytest.raises(SystemExit, match=r"luna: 1 absent \(b\)"):
        eb.validate_dumps({"luna": (rec, {"a": full["a"]}, [])}, ["a", "b"])
    with pytest.raises(SystemExit, match=r"haiku: 0 absent, 1 empty \(b\)"):
        eb.validate_dumps({"luna": (rec, full, []), "haiku": (rec, {"a": full["a"], "b": {}}, [])}, ["a", "b"])
    eb.validate_sigma({"m1": 5.0, "m2": 4.0}, ["m1", "m2"], Path("noise.json"))
    with pytest.raises(SystemExit, match="m2, m3"):
        eb.validate_sigma({"m1": 5.0, "m2": float("nan")}, ["m1", "m2", "m3"], Path("noise.json"))


def test_nan_prints_as_nan(eb):
    """Bug class: a NaN SE printed d/SE as 0.0."""
    assert eb.num(float("nan"), ".1f") == "nan" and eb.num(None, ".1f") == "-" and eb.num(1.25, ".1f") == "1.2"
    assert np.isnan(eb.ratio(0.0, 0.0)) and np.isnan(eb.ratio(0.01, float("nan"))) and eb.ratio(0.01, 0.005) == 2.0
    assert np.isnan(eb.paired_sd(np.zeros((1, 2)), 0, 1))
