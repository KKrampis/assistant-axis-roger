#!/usr/bin/env python3
"""Error bars on the response-judging mixes (Roger, 2026-11-07: "do you have a way to put error bars on those rho and
quality numbers?"; "I'm interested in the variance of the relative answers, not the variance in the absolute score").

The arms are those of judge_response_pareto.py --judge mix: each judge alone at its settled design and the golden
splits of three and of four judges, read from the settled dumps (settled61/<judge>3.json.gz, the thirds, or
settled61/<judge>.json.gz, the ninths).  Every draw below is applied identically to every arm, axis and variant, and
what is reported is each arm's paired difference from a pre-specified reference arm under the draw (--reference,
default the golden split of all four judges, the prior leaning), so that an axis or a question that is hard for every
judge cancels.  Until 2026-11-08 the reference was the best golden split on the same data, the maximum of five
correlated estimates, which made its rivals' differences read strong (the code review of that day, § C2;
Roger: "fix up the code that generates the table to produce more honest output"); --reference best keeps that
reading, labelled as such.  Three variance components:

1. Redrawing the axes: a bootstrap over the axes of each arm's per-axis rho (the mean over the 12 projection
   variants), the same axis resample for every arm.  The headline SE: each axis's rho already carries that axis's
   question and judging noise, so the axis bootstrap holds both.
2. Redrawing the questions: a bootstrap over the dump's question positions (every arm keeps its items with their judge
   assignment; the positions are resampled with replacement, the entity means recomputed with the multiplicities), one
   weight vector a draw for every arm.
3. Rejudging: Gaussian noise with each judge's per-item rejudge sd added to every item, one draw per (judge, axis,
   item) shared by every arm that holds the item.  The sd comes from pairs of cells that judged the same responses
   under near-identical designs (REPEAT_CELLS: the stacked plain cells at k = 2, 4 and 6 for the LLM judges, 12, 24
   and 31 axes a request for Jev): the sd of the centred pair difference over root 2.  The LLM judges' pairs differ
   a little in design, so their sd overstates pure rejudging slightly; Jev is deterministic given a request, so its
   sd is the effect of packaging the request differently.  Written once to <output_dir>/judge_response_rejudge_noise.json
   and read from there after.

The three are reported separately: d / SE is the axis SE's alone (the components were added in quadrature until
2026-11-08, which counted the question noise twice).  The arm chosen as best on these data is itself a selection: the
selection table gives, within the axis bootstrap and within the question draws, the probability that each split is
best, and the observed best's margins corrected for the selection (the observed margin less the draws' mean of the
draws' best minus the observed best's value).  Each arm's difference at slot 0 and at slot 6 (six variants each) is
shown beside the twelve-variant mean (the review's § C1: the margins differ by slot).  Also each arm's rho on each of
the three ninths of a third dump (parts 0, 3 and 6 of the split in 9) as a cruder check of (2), and with
--drop_instructions the effect on every arm of dropping one and two of the entity's instructions from the judged items
(the vectors keep them all: this is the judging side of "more instructions per entity" only).  A value that cannot be
computed prints as nan (it printed as 0.0 until 2026-11-08).

The inputs are checked before any draw: every dump must hold items on every axis of --axes_file, and every judge must
have a finite sigma in the noise file (when --B_rejudge is above 0); a SystemExit names what is missing.

Output: <output_dir>/judge_response_error_bars_<third|ninth>.json (an envelope with the table, the selection table and
the draws' sizes; schema_version 2 since 2026-11-08: ``reference``, ``reference_choice``, ``selection``, ``d_vs_reference``
in place of ``d_vs_best``, ``d_over_se_a``, the slot columns, no ``d_se_all``), and the table on stdout.  To redo on
another data set (the October tree): make each judge's settled dump there with judge_response_pareto.py --stack_group
g61 --judge <luna|haiku|gemini|jev> (the --judge <luna3|...> runs for the thirds) with that tree's --experiments_dir,
--data_dir and --cache_dir, then run this script with the same flags.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata

_SCRIPT_PATH = Path(__file__).resolve()
REPO = _SCRIPT_PATH.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import judge_response_pareto as jp  # noqa: E402
from assistant_axis import json_metadata  # noqa: E402
from assistant_axis.judge_score_combine import tier_judge_weights  # noqa: E402
from assistant_axis.provenance import CACHE_POLICIES, current_file_input, current_files_input, load_and_register  # noqa: E402

rob = jp.rob

#: cells that judged the same responses under near-identical designs, per model: the rejudge noise is read off their
#: pairwise differences (the ninth's stacked plain cells for the LLM judges, Gemini's on its 1/27 part; Jev's noul
#: at three request sizes)
REPEAT_CELLS = {
    jp.LUNA: ["@rk_pnn20_s9p0g61_k2", "@rk_pnn20_s9p0g61_k4", "@rk_pnn20_s9p0g61_k6"],
    jp.HAIKU: ["@rk_pnn20_s9p0g61_k2", "@rk_pnn20_s9p0g61_k4", "@rk_pnn20_s9p0g61_k6"],
    jp.GEMINI: ["@rk_pnn20_s27p0g61_k2", "@rk_pnn20_s27p0g61_k4", "@rk_pnn20_s27p0g61_k6"],
    jp.JEV: ["@jb61_noul_a20m31_s9p0", "@jb61_noul_a20m24_s9p0", "@jb61_noul_a20m12_s9p0"],
}
NOISE_FILE = "judge_response_rejudge_noise.json"
SCHEMA_VERSION = 2
#: The pre-specified reference arm (Roger's leaning before the October revisit: every judge, each response by one)
REFERENCE_DEFAULT = "split: all four"
BEST = "best"


# ----------------------------------------------------------------------------------------------------------------
# pure pieces (tested in results_analysis/tests/test_judge_response_error_bars.py)

def rejudge_sigma(pairs: Iterable[Tuple[Dict, Dict]]) -> Tuple[float, int, float]:
    """(per-item rejudge sd, items, mean |shift|) from pairs of cells on the same items: for each pair the difference
    on the common items, centred (a shift between designs is not rejudging noise); the sd of all the centred
    differences over root 2."""
    diffs, shifts = [], []
    for a, b in pairs:
        common = [k for k in a if k in b]
        if len(common) < 10:
            continue
        d = np.array([a[k] - b[k] for k in common], dtype=float)
        shifts.append(abs(float(d.mean())))
        diffs.append(d - d.mean())
    if not diffs:
        return float("nan"), 0, float("nan")
    d = np.concatenate(diffs)
    return float(d.std() / np.sqrt(2)), int(len(d)), float(np.mean(shifts))


def member_arrays(sel: Dict[Tuple[str, int, int], float], ent_index: Dict[str, int], q_index: Dict[int, int],
                  rank: Dict[str, int], item_index: Dict[Tuple[str, int, int], int]) -> dict:
    """One arm member's items as arrays: entity index, question index, score, instruction index, the item's ninth
    ((q + rank) % 9, the cut the dumps' thirds are built from) and its index in the judge's own item list."""
    keys = [k for k in sel if k[0] in ent_index]
    return dict(e=np.array([ent_index[k[0]] for k in keys], dtype=np.int64),
                qi=np.array([q_index[k[2]] for k in keys], dtype=np.int64),
                v=np.array([sel[k] for k in keys], dtype=float),
                p=np.array([k[1] for k in keys], dtype=np.int64),
                ninth=np.array([(k[2] + rank[k[0]]) % 9 for k in keys], dtype=np.int64),
                ii=np.array([item_index[k] for k in keys], dtype=np.int64))


def blended_means(members: Sequence[dict], weights: Dict[str, float], n_entities: int, wq: Optional[np.ndarray] = None,
                  ninth_part: Optional[int] = None, eps: Optional[Dict[str, np.ndarray]] = None,
                  drop_p: Sequence[int] = ()) -> np.ndarray:
    """The arm's blended per-entity means (nan where no member scored the entity), as combine_tier_judges blends
    them: each member's mean over its items, weighted by question multiplicity wq, restricted to one ninth or to
    the instructions not in drop_p, its scores shifted by eps[judge][item] when rejudging; the judges' means
    weighted and renormalised over the judges that scored the entity."""
    num = np.zeros(n_entities)
    den = np.zeros(n_entities)
    for mb in members:
        w = np.ones(len(mb["v"])) if wq is None else wq[mb["qi"]]
        if ninth_part is not None:
            w = w * (mb["ninth"] == ninth_part)
        for dp in drop_p:
            w = w * (mb["p"] != dp)
        v = mb["v"] if eps is None else mb["v"] + eps[mb["judge"]][mb["ii"]]
        s = np.bincount(mb["e"], weights=w * v, minlength=n_entities)
        c = np.bincount(mb["e"], weights=w, minlength=n_entities)
        has = c > 0
        num += weights[mb["model"]] * np.where(has, s / np.where(has, c, 1.0), 0.0)
        den += weights[mb["model"]] * has
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def spearman_each(m: np.ndarray, pv: Dict[str, np.ndarray]) -> np.ndarray:
    """Spearman rho of the means m with each variant's projection vector (nan entries of either dropped; nan below
    three pairs), in pv's order."""
    out = np.empty(len(pv))
    for i, p in enumerate(pv.values()):
        mask = np.isfinite(m) & np.isfinite(p)
        if mask.sum() < 3:
            out[i] = np.nan
            continue
        out[i] = np.corrcoef(rankdata(m[mask]), rankdata(p[mask]))[0, 1]
    return out


# ----------------------------------------------------------------------------------------------------------------

class Arrays:
    """Everything the draws need, built once: per axis the projection vectors and every arm's member arrays."""

    def __init__(self, data: jp.Data, proj: dict, vkeys: List[str], loaded: Dict[str, tuple], arms: List[dict]):
        self.arms = arms
        self.model_of = {j: loaded[j][0]["model"] for j in loaded}
        self.weights = tier_judge_weights(list(self.model_of.values()))
        bare_names = sorted(data.rank)
        lifted = sorted(rob.lift_scores({n: float(i) for i, n in enumerate(bare_names)}, data.kinds).items(), key=lambda kv: kv[1])
        self.ent_bare = [bare_names[int(v)] for _, v in lifted]
        self.ent_lifted = [k for k, _ in lifted]
        self.ent_index = {b: i for i, b in enumerate(self.ent_bare)}
        self.n_entities = len(self.ent_bare)
        self.Q = sorted({q for j in loaded for it in loaded[j][1].values() for (_, _, q) in it})
        self.q_index = {q: i for i, q in enumerate(self.Q)}
        self.instructions = sorted({p for j in loaded for it in loaded[j][1].values() for (_, p, _) in it})
        self.axes = []
        for ax in data.axes:
            poles = {ax.pos, ax.neg}
            pv = {vk: np.array([proj[ax.axis_dir][vk].get(k, np.nan) if self.ent_bare[i] not in poles else np.nan
                                for i, k in enumerate(self.ent_lifted)], dtype=float) for vk in vkeys}
            item_index = {j: {k: i for i, k in enumerate(loaded[j][1][ax.axis_dir])} for j in loaded}
            n_items = {j: len(item_index[j]) for j in loaded}
            members = []
            for a in arms:
                ms = []
                for j, items, share in a["members"]:
                    sel = jp.subsample(items[ax.axis_dir], data.rank, data.qabs, jp.FRACTION_K, 0, share)
                    ms.append(dict(judge=j, model=self.model_of[j],
                                   **member_arrays(sel, self.ent_index, self.q_index, data.rank, item_index[j])))
                members.append(ms)
            self.axes.append((ax, pv, members, n_items))
        self.fam_of: Dict[str, List[int]] = {}
        for ai, a in enumerate(arms):
            self.fam_of.setdefault(a["family"], []).append(ai)
        self.fams = list(self.fam_of)

    def arm_rhos(self, sigma: Optional[Dict[str, float]] = None, rng=None, per_variant: bool = False, **kw) -> np.ndarray:
        """(n_arms, n_axes): each arm's mean rho over the variants per axis under the draw (kw: wq, ninth_part,
        drop_p; sigma with rng: rejudging noise, one draw per judge and item shared by every arm); with
        ``per_variant``, (n_arms, n_axes, n_variants) unaveraged."""
        res = None
        for xi, (ax, pv, members, n_items) in enumerate(self.axes):
            eps = {j: rng.normal(0.0, sigma[self.model_of[j]], n) for j, n in n_items.items()} if sigma else None
            for ai, ms in enumerate(members):
                m = blended_means(ms, self.weights, self.n_entities, eps=eps, **kw)
                r = spearman_each(m, pv)
                if res is None:
                    res = np.empty((len(self.arms), len(self.axes)) + ((len(r),) if per_variant else ()))
                res[ai, xi] = r if per_variant else np.nanmean(r)
        return res

    def by_family(self, res: np.ndarray) -> np.ndarray:
        """(n_families, n_axes): a family's arms (a split's assignments of the shares) averaged."""
        return np.array([res[idx].mean(axis=0) for idx in self.fam_of.values()])


def validate_dumps(loaded: Dict[str, tuple], axes_dirs: Sequence[str]) -> None:
    """Every settled dump holds items on every axis (the review of 2026-11-08, § A10: a missing axis raised a bare
    KeyError, an empty one dropped the judge from a split's blend without a word); a SystemExit naming the gaps."""
    gaps = {}
    for j, (rec, items, _cp) in loaded.items():
        absent = [a for a in axes_dirs if a not in items]
        empty = [a for a in axes_dirs if a in items and not items[a]]
        if absent or empty:
            gaps[j] = (absent, empty)
    if gaps:
        raise SystemExit("settled dumps without items on every axis: " + "; ".join(
            f"{j}: {len(a)} absent{' (' + ', '.join(a[:3]) + ')' if a else ''}, {len(e)} empty{' (' + ', '.join(e[:3]) + ')' if e else ''}"
            for j, (a, e) in gaps.items()) + f" (of {len(axes_dirs)}); remake them with judge_response_pareto.py --stack_group g61 --judge <judge>")


def validate_sigma(sigma: Dict[str, float], models: Sequence[str], path: Path) -> None:
    """Every judge has a finite rejudge sd (a SystemExit naming the noise file and --recompute_noise otherwise)."""
    bad = [m for m in models if m not in sigma or sigma[m] is None or not math.isfinite(float(sigma[m]))]
    if bad:
        raise SystemExit(f"{path}: no finite rejudge sd for {', '.join(bad)} (has {sorted(sigma)}); rerun with "
                         "--recompute_noise once the REPEAT_CELLS exist, or --B_rejudge 0")


def reference_index(fams: Sequence[str], point: np.ndarray, reference: str) -> Tuple[int, str]:
    """(index, choice) of the reference arm: the family named (pre-specified), or with ``best`` the best golden split on
    these data (chosen on the same data, so the differences from it are optimistic; the reading before 2026-11-08)."""
    if reference == BEST:
        splits = [i for i, f in enumerate(fams) if f.startswith("split")]
        if not splits:
            raise SystemExit("--reference best: no golden split among the arms")
        return max(splits, key=lambda i: point[i]), "best split on these data (selected on the same data: optimistic)"
    if reference not in fams:
        raise SystemExit(f"--reference {reference!r}: no such arm here (the arms: {', '.join(fams)})")
    return list(fams).index(reference), "pre-specified"


def question_draws(A: "Arrays", rng, B: int) -> np.ndarray:
    """(B, n_families): each draw one multinomial weight vector over the question positions, the same for every arm and
    axis (paired)."""
    nQ = len(A.Q)
    D = np.empty((B, len(A.fams)))
    for b in range(B):
        wq = rng.multinomial(nQ, np.full(nQ, 1.0 / nQ)).astype(float)
        D[b] = A.by_family(A.arm_rhos(wq=wq)).mean(axis=1)
    return D


def axis_draws(per_axis: Dict[str, np.ndarray], rng, B: int) -> Dict[str, np.ndarray]:
    """{name: (B, n_families)} for each (n_families, n_axes) array of ``per_axis``: each draw one resample of the axes,
    the same for every family and every array (paired)."""
    n_axes = next(iter(per_axis.values())).shape[1]
    out = {k: np.empty((B, v.shape[0])) for k, v in per_axis.items()}
    for b in range(B):
        idx = rng.integers(0, n_axes, n_axes)
        for k, v in per_axis.items():
            out[k][b] = v[:, idx].mean(axis=1)
    return out


def rejudge_draws(A: "Arrays", rng, B: int, sigma: Dict[str, float]) -> np.ndarray:
    """(B, n_families): each draw one noise draw per (judge, axis, item), shared by every arm that holds the item."""
    D = np.empty((B, len(A.fams)))
    for b in range(B):
        D[b] = A.by_family(A.arm_rhos(sigma=sigma, rng=rng)).mean(axis=1)
    return D


def paired_sd(D: np.ndarray, i: int, ref: int) -> float:
    """The sd over the draws of arm i's difference from the reference (nan with fewer than two draws)."""
    return float((D[:, i] - D[:, ref]).std(ddof=1)) if len(D) > 1 else float("nan")


def selection_table(D: np.ndarray, point: np.ndarray, candidates: Sequence[int], ref: int) -> dict:
    """The selection-aware reading of ``candidates`` (the golden splits) under the draws D (n_draws x n_families):
    ``p_best`` the share of draws in which each is the largest; the observed best and runner-up; ``selection_bias``,
    the draws' mean of (the draws' largest minus the observed best's value), the optimism of choosing the maximum on the
    same data; and the observed best's margins over the reference and over the runner-up, each less that bias.  All nan
    without draws."""
    cand = list(candidates)
    best = max(cand, key=lambda i: point[i])
    others = [i for i in cand if i != best]
    runner = max(others, key=lambda i: point[i]) if others else None
    out = dict(observed_best=best, runner_up=runner, n_draws=int(len(D)),
               margin_vs_reference=float(point[best] - point[ref]),
               margin_vs_runner_up=float(point[best] - point[runner]) if runner is not None else float("nan"))
    if len(D) == 0:
        out.update(p_best={i: float("nan") for i in cand}, selection_bias=float("nan"),
                   margin_vs_reference_corrected=float("nan"), margin_vs_runner_up_corrected=float("nan"))
        return out
    sub = D[:, cand]
    winners = np.argmax(sub, axis=1)
    bias = float(np.mean(sub.max(axis=1) - D[:, best]))
    out.update(p_best={i: float(np.mean(winners == c)) for c, i in enumerate(cand)}, selection_bias=bias,
               margin_vs_reference_corrected=out["margin_vs_reference"] - bias,
               margin_vs_runner_up_corrected=out["margin_vs_runner_up"] - bias)
    return out


def num(x, spec: str) -> str:
    """A number for the tables: nan as nan (never 0.0), None as a dash."""
    if x is None:
        return "-"
    x = float(x)
    return "nan" if not math.isfinite(x) else format(x, spec)


def ratio(d: float, se: float) -> float:
    """d / se, nan when se is nan or not positive."""
    return d / se if math.isfinite(se) and se > 0 else float("nan")


def rejudge_noise(data: jp.Data, path: Path, policy: str, inputs: list, recompute: bool) -> Dict[str, float]:
    """{model: per-item rejudge sd}, from REPEAT_CELLS on data's axes; written to path with provenance, read from
    there when present."""
    if path.exists() and not recompute:
        payload, _spec, _check = load_and_register(path, dep_key="rejudge_noise", inputs=inputs, policy=policy)
        return {m: v["sigma"] for m, v in payload.items()}
    record, paths = {}, []
    for model, labels in REPEAT_CELLS.items():
        pairs, n_axes = [], 0
        for ax in data.axes:
            cells = {lab: data.cell(ax.axis_dir, model, lab) for lab in labels}
            if any(c is None for c in cells.values()):
                continue
            n_axes += 1
            paths += [data.E / f"{ax.axis_dir}{rob.TIER_EVAL_SUFFIX}" / f"{model}{lab}" / "scores_responses.json" for lab in labels]
            pairs += [(cells[a], cells[b]) for a, b in itertools.combinations(labels, 2)]
        sigma, n, shift = rejudge_sigma(pairs)
        record[model] = dict(sigma=sigma, n_items=n, n_pairs=len(pairs), n_axes=n_axes, mean_abs_shift=shift, cells=labels)
        print(f"[rejudge noise] {model}: sd {sigma:.2f} over {n} items of {len(pairs)} pairs on {n_axes} axes; "
              f"mean |shift| between cells {shift:.2f}", file=sys.stderr)
    cells_input = current_files_input(dep_key="repeat_cells", paths=paths)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_metadata(record, inputs=[cells_input], title="per-item rejudge noise of the response judges"), indent=1))
    inputs.append(current_file_input(dep_key="rejudge_noise", path=path))
    return {m: v["sigma"] for m, v in record.items()}


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments_dir", default=str(rob.DEFAULT_EXPERIMENTS_DIR))
    ap.add_argument("--data_dir", default=str(rob.DEFAULT_DATA_DIR))
    ap.add_argument("--instructions_dir", default=str(jp.DEFAULT_INSTRUCTIONS_DIR),
                    help=f"the May corpus pin, the data/ of commit {jp.CORPUS_PIN_COMMIT} (default inside the repository; a "
                         "/tmp path until 2026-11-08)")
    ap.add_argument("--responses_dir", default=None, help="the responses tree; default --data_dir")
    ap.add_argument("--cache_dir", default=str(rob.DEFAULT_EXPERIMENTS_DIR / "_tier_eval_scratch" / "robustness_cache"))
    ap.add_argument("--axes_file", default=jp.AXES_61)
    ap.add_argument("--output_dir", default=str(rob.DEFAULT_EXPERIMENTS_DIR / "response_pareto"))
    ap.add_argument("--dumps", choices=["third", "ninth"], default="third",
                    help="the settled dumps to read: the thirds (settled61/<judge>3.json.gz) or the ninths (<judge>.json.gz)")
    ap.add_argument("--reference", default=REFERENCE_DEFAULT,
                    help=f"the arm every difference is taken from: an arm's family name (default {REFERENCE_DEFAULT!r}, "
                         f"pre-specified), or {BEST!r}, the best golden split on these data (the reading before 2026-11-08, "
                         "optimistic: it was chosen on the same data)")
    ap.add_argument("--B_questions", type=int, default=200)
    ap.add_argument("--B_axes", type=int, default=2000)
    ap.add_argument("--B_rejudge", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261107)
    ap.add_argument("--drop_instructions", action="store_true", help="also the effect of dropping one and two instructions from the judged items")
    ap.add_argument("--recompute_noise", action="store_true", help=f"re-estimate the rejudge noise although {NOISE_FILE} exists")
    ap.add_argument("--cache-policy", choices=CACHE_POLICIES, default="warn")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    E, data_dir, out = Path(args.experiments_dir), Path(args.data_dir).resolve(), Path(args.output_dir)
    data = jp.Data(E, Path(args.axes_file), data_dir, Path(args.instructions_dir), args.responses_dir)
    inputs = [current_file_input(dep_key="producer_script", path=_SCRIPT_PATH)] + list(data.inputs)
    suffix = "3" if args.dumps == "third" else ""
    loaded = {}
    for j in jp.MIX_JUDGES:
        p = jp.settled_path(E, j + suffix)
        if not p.exists():
            print(f"no settled dump for {j}: {p} (run judge_response_pareto.py --stack_group g61 --judge {j}{suffix})", file=sys.stderr)
            continue
        loaded[j] = jp.load_settled(p)
        inputs.append(current_file_input(dep_key=f"dump_{j}", path=p))
    if len(loaded) < 2:
        raise SystemExit("fewer than two settled dumps")
    # the inputs checked before any draw (the review of 2026-11-08, § A10)
    validate_dumps(loaded, [ax.axis_dir for ax in data.axes])
    sigma = rejudge_noise(data, out / NOISE_FILE, args.cache_policy, inputs, args.recompute_noise)
    if args.B_rejudge > 0:
        validate_sigma(sigma, [loaded[j][0]["model"] for j in loaded], out / NOISE_FILE)
    _variants, vkeys, proj = jp.projections(data, Path(args.cache_dir), data_dir)
    arms = [a for a in jp.mix_arms(loaded) if "@every" not in a["key"]]        # alone, and the golden splits
    A = Arrays(data, proj, vkeys, loaded, arms)
    print(f"{A.n_entities} entities, {len(A.Q)} question positions, {len(A.instructions)} instructions, {len(arms)} arms, {len(A.axes)} axes",
          file=sys.stderr)

    # the point estimates: per axis, the mean over the 12 variants and over each slot's six
    per_variant = A.arm_rhos(per_variant=True)                       # (arms, axes, variants)
    slot_masks = {"slot 0": np.array([vk.startswith("s0") for vk in vkeys]), "slot 6": np.array([vk.startswith("s6") for vk in vkeys])}
    per_axis = {"all": A.by_family(np.nanmean(per_variant, axis=2)),
                **{s: A.by_family(np.nanmean(per_variant[:, :, m], axis=2)) for s, m in slot_masks.items() if m.any()}}
    point_ax = per_axis["all"]
    point = point_ax.mean(axis=1)
    point_slot = {s: v.mean(axis=1) for s, v in per_axis.items() if s != "all"}
    ref, ref_choice = reference_index(A.fams, point, args.reference)
    # the draws, in the order (and with the generator calls) of the script before 2026-11-08, so that a seed reproduces
    # its draws: questions, axes (one resample for every family, every slot), rejudging
    rng = np.random.default_rng(args.seed)
    DQ = question_draws(A, rng, args.B_questions)
    DA_by = axis_draws(per_axis, rng, args.B_axes)
    DA = DA_by["all"]
    DR = rejudge_draws(A, rng, args.B_rejudge, sigma) if args.B_rejudge > 0 else np.empty((0, len(A.fams)))
    # the third's three ninths (parts 0, 3 and 6 of the split in 9) as a cruder check; the ninth dumps hold part 0 only
    ninths = {p: A.by_family(A.arm_rhos(ninth_part=p)).mean(axis=1) for p in (0, 3, 6)} if args.dumps == "third" else None
    drops = None
    if args.drop_instructions:
        P = A.instructions
        d1 = np.array([A.by_family(A.arm_rhos(drop_p=(p,))).mean(axis=1) for p in P])
        d2 = np.array([A.by_family(A.arm_rhos(drop_p=pp)).mean(axis=1) for pp in itertools.combinations(P, 2)])
        drops = dict(instructions=P, drop_one=d1.tolist(), drop_two=d2.tolist())

    splits = [i for i, f in enumerate(A.fams) if f.startswith("split")]
    sel = {"axes": selection_table(DA, point, splits, ref), "questions": selection_table(DQ, point, splits, ref)}
    order = sorted(range(len(A.fams)), key=lambda i: -point[i])
    sd = lambda D, i: float(D[:, i].std(ddof=1)) if len(D) > 1 else float("nan")
    labels = {j: loaded[j][0]["label"] for j in loaded}
    weights_raw = jp.mix_blend_weights({j: loaded[j][0]["model"] for j in loaded})
    print(f"\n{args.dumps} dumps ({'; '.join(labels.values())}); {len(A.axes)} axes, mean over the {len(vkeys)} variants; "
          f"draws: questions {args.B_questions}, axes {args.B_axes}, rejudging {args.B_rejudge}; blended "
          f"{jp.blend_weights_text(weights_raw)}")
    print(f"paired differences from the reference, {A.fams[ref]} ({ref_choice}); SE a = redrawing the axes (the headline: "
          "each axis's rho carries its own question and judging noise), SE q = redrawing the questions, SE r = rejudging, "
          "each shown alone; d/SE = d / SE a; slot 0 and slot 6: the difference over each slot's six variants")
    print("| arm | rho | quality | d vs reference | SE a | d/SE | SE q | SE r | d slot 0 | d slot 6 | P(best), axes | P(best), questions |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for i in order:
        r = float(point[i]); q = 1 / (1 - r)
        d = r - float(point[ref])
        ds = dict(q=paired_sd(DQ, i, ref), a=paired_sd(DA, i, ref), r=paired_sd(DR, i, ref))
        d_slot = {s: float(v[i] - v[ref]) for s, v in point_slot.items()}
        d_slot_se = {s: paired_sd(DA_by[s], i, ref) for s in point_slot}
        pb = {k: sel[k]["p_best"].get(i) for k in sel}
        print(f"| {A.fams[i]}{' (reference)' if i == ref else ''} | {r:.4f} | {q:.3f} | {d:+.4f} | {num(ds['a'], '.4f')} | "
              f"{num(ratio(d, ds['a']), '.1f')} | {num(ds['q'], '.4f')} | {num(ds['r'], '.4f')} | "
              f"{num(d_slot.get('slot 0'), '+.4f')} | {num(d_slot.get('slot 6'), '+.4f')} | {num(pb['axes'], '.2f')} | {num(pb['questions'], '.2f')} |")
        row = dict(arm=A.fams[i], rho=r, quality=q, d_vs_reference=d, d_se_a=ds["a"], d_over_se_a=ratio(d, ds["a"]),
                   d_se_q=ds["q"], d_se_r=ds["r"], se_q=sd(DQ, i), se_a=sd(DA, i), se_r=sd(DR, i),
                   rho_slot={s: float(v[i]) for s, v in point_slot.items()}, d_slot=d_slot, d_slot_se_a=d_slot_se,
                   p_best_axes=pb["axes"], p_best_questions=pb["questions"],
                   ninths=[float(ninths[p][i]) for p in (0, 3, 6)] if ninths else None,
                   d9_vs_reference=[float(ninths[p][i] - ninths[p][ref]) for p in (0, 3, 6)] if ninths else None)
        if drops:
            r1 = np.array(drops["drop_one"])[:, i]; r2 = np.array(drops["drop_two"])[:, i]
            row.update(drop_one=float(r1.mean()), drop_one_sd=float(r1.std(ddof=1)) if len(r1) > 1 else float("nan"),
                       drop_two=float(r2.mean()))
        rows.append(row)
    print("\nselection: the best golden split on these data and its margins, corrected for having been chosen on them "
          "(less the draws' mean of the draws' best minus its value)")
    print("| draws | observed best | P(best) | margin vs reference | corrected | margin vs runner-up | corrected | selection bias |")
    print("|---|---|---|---|---|---|---|---|")
    selection = {}
    for k, s in sel.items():
        b, ru = s["observed_best"], s["runner_up"]
        print(f"| {k} ({s['n_draws']}) | {A.fams[b]} | {num(s['p_best'][b], '.2f')} | {s['margin_vs_reference']:+.4f} | "
              f"{num(s['margin_vs_reference_corrected'], '+.4f')} | {num(s['margin_vs_runner_up'], '+.4f')} "
              f"({A.fams[ru] if ru is not None else '-'}) | {num(s['margin_vs_runner_up_corrected'], '+.4f')} | "
              f"{num(s['selection_bias'], '.4f')} |")
        selection[k] = dict(s, observed_best=A.fams[b], runner_up=A.fams[ru] if ru is not None else None,
                            p_best={A.fams[i]: v for i, v in s["p_best"].items()})
    if ninths:
        print(f"\n| arm | ninth 0 | ninth 3 | ninth 6 | d vs reference, mean of 3 | SE |")
        print("|---|---|---|---|---|---|")
        for row in rows:
            d9 = row["d9_vs_reference"]
            print(f"| {row['arm']} | {row['ninths'][0]:.4f} | {row['ninths'][1]:.4f} | {row['ninths'][2]:.4f} | {np.mean(d9):+.4f} | "
                  f"{num(np.std(d9, ddof=1) / np.sqrt(3), '.4f')} |")
    if drops:
        print(f"\ninstructions {drops['instructions']}; dropping instructions from the judged items only (the vectors keep them all)")
        print("| arm | all | one dropped (mean) | d | sd over which | two dropped (mean) | d |")
        print("|---|---|---|---|---|---|---|")
        for row in rows:
            print(f"| {row['arm']} | {row['rho']:.4f} | {row['drop_one']:.4f} | {row['drop_one'] - row['rho']:+.4f} | {num(row['drop_one_sd'], '.4f')} | "
                  f"{row['drop_two']:.4f} | {row['drop_two'] - row['rho']:+.4f} |")
    result = dict(schema_version=SCHEMA_VERSION, dumps=args.dumps, labels=labels, weights=A.weights, weights_raw=weights_raw,
                  sigma=sigma, reference=A.fams[ref], reference_choice=ref_choice, reference_arg=args.reference,
                  headline_se="axes", n_axes=len(A.axes), n_questions=len(A.Q), instructions=A.instructions,
                  B=dict(questions=args.B_questions, axes=args.B_axes, rejudge=args.B_rejudge),
                  seed=args.seed, variants=vkeys, rows=rows, selection=selection, drops=drops)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"judge_response_error_bars_{args.dumps}.json"
    p.write_text(json.dumps(json_metadata(result, inputs=inputs, title=f"error bars on the response-judging mixes, {args.dumps} dumps"), indent=1))
    print(f"wrote {p}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
