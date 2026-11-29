#!/usr/bin/env python3
"""The share of axes judged one axis a call, read by the exchange rate between share and coverage (Roger, 2026-11-07:
"average the quality score for the different percentages, compare their average-over-12, and compare the resulting
quality/price slope to the slope between the top two hollow circle plotted points").

For one judge at one stacking format and k, from the figure JSON judge_response_pareto.py --stack_group g61 writes
(judge_response_pareto_61[_<judge>][_<format>].json): for each share of the worst axes (10, 15, 20, 25%) the quality
1 / (1 - mean rho), rho averaged over the 12 projection variants (the one definition the error bars, the pooled plotter
and the anchor use; until 2026-11-08 this script averaged each panel's 1 / (1 - rho) instead, the review's § D "two
definitions of quality"), at each coverage the JSON holds (its measured base, by the point's own coverage, a ninth or a
third; a third and every response extrapolated), with the full-run cost of each point; then the slopes in quality per
$100 between neighbouring shares at each coverage, against the slope of the coverage step from a third to all (the top
two hollow circles of an arm) and of the step from the lifted base to a third.  A share step that buys quality faster
than the coverage step is worth taking; the first that does not is where the share stops.  Each step's margin (its slope
over that reference slope; above 1 it pays; "n/a (reference slope <= 0)" when the reference slope is not positive, a
JSON null, since 2026-11-08) is printed beside it, and the stop under the calibration's spread of s (the
extrapolated points recomputed at the smallest and the largest judge's s, 0.94-1.30 on 2026-11-07): the reference slope
is between two extrapolated points, so it moves with s (the review of 2026-11-08, § C3: for Haiku the rule decided
within noise).

Read on 2026-11-07: Haiku labelled k=4 stops at 15% (10 to 15% pays at every coverage, the steps above are flat or
negative); Luna k=4 plain at 20%; Gemini k=6 plain at 25%, every step paying, so a larger share might still pay for
Gemini.

The figure JSON: --figure_json, or the one of judge_response_pareto_61[_<judge>].json and its _<format name> variant
that holds the requested format's arms (at least two shares with both a third and an all point); when neither or both
do, --figure_json is required.  A share whose third-to-all slope is missing ends the reading with no stop (None), never
with the first share.

usage:
  judge_response_share_rate.py --judge haiku --format rk_pl --k 4
  judge_response_share_rate.py --judge luna --k 4          # plain, judge_response_pareto_61.json
  judge_response_share_rate.py --judge gemini --k 6
Prints a Markdown table and the slopes; --json PATH writes them with provenance (schema_version 2 since 2026-11-08:
quality as 1 / (1 - mean rho), the margins, the stops under the s spread, the figure JSON's choice).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_SCRIPT_PATH = Path(__file__).resolve()
REPO = _SCRIPT_PATH.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from assistant_axis import json_metadata  # noqa: E402
from assistant_axis.provenance import current_file_input  # noqa: E402

MODELS = {"luna": "gpt-5.6-luna", "haiku": "claude-haiku-5-5", "gemini": "gemini-3.1-flash-lite"}
FORMATS = {"rk_pn": "plain", "rk_pl": "labelled", "rk_pa": "axis by axis"}
#: the arm keys' format letters (judge_response_pareto.py: "@{fmt}x{pct}k{k}" with fmt the rubric name)
COVERAGES = [("ninth", "ninth x 3/3"), ("third", "1/3"), ("all", "all"), ("lift", "lift")]
#: a point's coverage, named (the measured base is keyed "ninth x 3/3" whatever its coverage: a third dump's is a third)
COVERAGE_NAMES = ((1 / 9, "ninth"), (1 / 3, "third"), (1.0, "all"))
SHARES = (10, 15, 20, 25)
SCHEMA_VERSION = 2


def mean_quality(point: dict) -> float:
    """The quality of a point: 1 / (1 - mean rho), rho averaged over the variants (one definition project-wide since
    2026-11-08; the mean over the panels of 1 / (1 - rho) until then)."""
    return float(1.0 / (1.0 - np.mean(np.array(list(point["rho"].values()), dtype=float))))


def coverage_name(point: dict) -> Optional[str]:
    """"ninth", "third" or "all" for a point at that coverage, else None (a 1/27 or 2/9 point)."""
    c = point.get("coverage")
    if c is None:
        return None
    return next((name for v, name in COVERAGE_NAMES if abs(c - v) < 1e-6), None)


def share_rows(points: Dict[str, dict], model: str, fmt: str, k: int, shares: Sequence[int] = SHARES) -> Dict[int, Dict[str, dict]]:
    """{share: {coverage: {"quality", "cost", "rho"}}} for the arms "<model>@<fmt>x<share>k<k>" at each coverage present:
    the measured base under the name of its coverage (a third dump's base is the third), the extrapolated "1/3" and
    "all", and the lifted base ("lift")."""
    rows: Dict[int, Dict[str, dict]] = {}
    for pct in shares:
        arm = f"{model}@{fmt}x{pct}k{k}"
        row = {}
        for _cov, key in COVERAGES:
            p = points.get(f"{arm}|{key}")
            if p is None:
                continue
            # the measured base by its own coverage (a point without one, from a hand-made JSON, by its key)
            cov = coverage_name(p) if key == "ninth x 3/3" and "coverage" in p else _cov
            if cov is None or cov in row:
                continue
            row[cov] = dict(quality=mean_quality(p), cost=float(p["cost"]), rho=float(np.mean(list(p["rho"].values()))))
        if row:
            rows[pct] = row
    if not rows:
        raise SystemExit(f"no arms {model}@{fmt}x<share>k{k} in the figure JSON")
    return rows


def require_reading(rows: Dict[int, Dict[str, dict]], what: str) -> None:
    """At least two shares with both a third and an all point (the review of 2026-11-08, § A10: one share, or none
    with both, printed a stop with no slope behind it)."""
    usable = [s for s in sorted(rows) if "third" in rows[s] and "all" in rows[s]]
    if len(usable) < 2:
        raise SystemExit(f"{what}: {len(usable)} share(s) with both a third and an all point ({usable}); the reading needs "
                         f"two or more (shares present: {sorted(rows)})")


def slope(a: dict, b: dict) -> float:
    """Quality per $100 from point a to point b (nan when the costs coincide)."""
    d = b["cost"] - a["cost"]
    return float(100.0 * (b["quality"] - a["quality"]) / d) if d else float("nan")


def share_slopes(rows: Dict[int, Dict[str, dict]]) -> dict:
    """Between neighbouring shares at each coverage; the coverage steps (lifted base to a third, a third to all) of each
    share; each share step's margin (its slope over the larger share's third-to-all slope); and which share each
    coverage's reading stops at: the last step that beats the larger share's third-to-all slope, or None when a step's
    third-to-all slope is missing before the reading stops (the rule cannot decide)."""
    shares = sorted(rows)
    out = {"between_shares": {}, "third_to_all": {}, "lift_to_third": {}, "margins": {}, "stops_at": {}}
    for cov in ("ninth", "third", "all"):
        if not all(cov in rows[s] for s in shares):
            continue
        out["between_shares"][cov] = {f"{a}->{b}": slope(rows[a][cov], rows[b][cov]) for a, b in zip(shares, shares[1:])}
    for s in shares:
        if "third" in rows[s] and "all" in rows[s]:
            out["third_to_all"][s] = slope(rows[s]["third"], rows[s]["all"])
        if "lift" in rows[s] and "third" in rows[s]:
            out["lift_to_third"][s] = slope(rows[s]["lift"], rows[s]["third"])
    for cov, steps in out["between_shares"].items():
        out["margins"][cov] = {}
        stop: Optional[int] = shares[0]
        decided = False
        for a, b in zip(shares, shares[1:]):
            rate = out["third_to_all"].get(b)
            step = steps[f"{a}->{b}"]
            # the margin is a ratio to a positive reference slope; a reference slope at or below zero has none (None,
            # printed "n/a (reference slope <= 0)"; it was step / rate, which inverts or is nan there, 2026-11-08, the
            # fifth review's § C 7), and a missing one gives nan; the stop rule below compares step and rate whatever
            # their signs
            out["margins"][cov][f"{a}->{b}"] = (
                float("nan") if rate is None or not math.isfinite(rate) else step / rate if rate > 0 else None)
            if decided:
                continue
            if rate is None or not math.isfinite(rate) or not math.isfinite(step):
                stop, decided = None, True
            elif step > rate:
                stop = b
            else:
                decided = True
        out["stops_at"][cov] = stop
    return out


def rescaled_points(points: Dict[str, dict], model: str, fmt: str, k: int, shares: Sequence[int], s_new: float) -> Dict[str, dict]:
    """The arms' points with every extrapolated point recomputed at the calibration scaling ``s_new`` in place of the
    point's own s: rho = rho_g x (1 + s_new x g), g = (rho / rho_g - 1) / s, rho_g the lifted base (its "lift" point, or
    the measured base where nothing is lifted), as judge_response_pareto.arm_points draws them."""
    out = dict(points)
    for pct in shares:
        arm = f"{model}@{fmt}x{pct}k{k}"
        base = points.get(f"{arm}|ninth x 3/3")
        if base is None:
            continue
        rho_g = (points.get(f"{arm}|lift") or base)["rho"]
        for key in ("1/9", "1/3", "all"):
            p = points.get(f"{arm}|{key}")
            if p is None or p.get("measured", True) or not p.get("s"):
                continue
            q = dict(p)
            q["rho"] = {vk: rho_g[vk] * (1 + s_new * ((r / rho_g[vk] - 1) / p["s"])) for vk, r in p["rho"].items()}
            out[f"{arm}|{key}"] = q
    return out


def s_spread(check: dict) -> Optional[Tuple[float, float]]:
    """(smallest, largest) s of the calibration's judges, or None for a JSON with none (before 2026-11-07)."""
    ss = [c["s"] for c in (check or {}).get("per_judge", {}).values() if c.get("s") is not None]
    return (min(ss), max(ss)) if ss else None


def panel_wins(points: Dict[str, dict], model: str, fmt: str, k: int, shares: Sequence[int], cov_key: str) -> Dict[str, int]:
    """How many of the variants the larger share leads in, per neighbouring pair, at one coverage."""
    out = {}
    for a, b in zip(shares, shares[1:]):
        pa, pb = points.get(f"{model}@{fmt}x{a}k{k}|{cov_key}"), points.get(f"{model}@{fmt}x{b}k{k}|{cov_key}")
        if pa and pb:
            out[f"{a}->{b}"] = int(sum(pb["rho"][v] > pa["rho"][v] for v in pa["rho"]))
    return out


def fmt_num(x: Optional[float], spec: str) -> str:
    """A number for the tables: nan as nan, None as a dash."""
    if x is None:
        return "-"
    return "nan" if not math.isfinite(x) else format(x, spec)


#: A margin share_slopes leaves as None: its reference slope (the larger share's third-to-all) is not positive.
NO_MARGIN = "n/a (reference slope <= 0)"


def fmt_margin(x: Optional[float]) -> str:
    """A margin for the tables: None (no positive reference slope) as NO_MARGIN, else as fmt_num."""
    return NO_MARGIN if x is None else fmt_num(x, ".2f")


def report(rows: Dict[int, Dict[str, dict]], slopes: dict, wins: Dict[str, Dict[str, int]], title: str,
           spread: Optional[Dict[str, dict]] = None) -> str:
    shares = sorted(rows)
    covs = [c for c in ("ninth", "third", "all") if all(c in rows[s] for s in shares)]
    lines = [f"**{title}**: quality 1/(1 - mean rho), rho averaged over the 12 panels, and the full-run cost", "",
             "| share | " + " | ".join({"ninth": "at the ninth", "third": "at a third", "all": "at all"}[c] for c in covs) + " |",
             "|---|" + "---|" * len(covs)]
    for s in shares:
        lines.append(f"| {s}% | " + " | ".join(f"{rows[s][c]['quality']:.3f}, ${rows[s][c]['cost']:.0f}" for c in covs) + " |")
    scovs = [c for c in covs if c in slopes["between_shares"]]
    lines += ["", "slopes, quality per $100 (margin: the step's slope over the larger share's third-to-all slope; above 1 "
              "the step pays):", "", "| step | " + " | ".join(f"{c} | margin" for c in scovs) + " |",
              "|---|" + "---|---|" * len(scovs)]
    for a, b in zip(shares, shares[1:]):
        lines.append(f"| {a}% to {b}% | " + " | ".join(
            f"{fmt_num(slopes['between_shares'][c][f'{a}->{b}'], '+.3f')} | "
            f"{fmt_margin(slopes['margins'][c].get(f'{a}->{b}', float('nan')))}"
            for c in scovs) + " |")
    lines.append("| a third to all (the top two hollow points) | " + ", ".join(
        f"{s}% {fmt_num(v, '+.3f')}" for s, v in slopes["third_to_all"].items()) + " |")
    if slopes["lift_to_third"]:
        lines.append("| the lifted base to a third | " + ", ".join(
            f"{s}% {fmt_num(v, '+.3f')}" for s, v in slopes["lift_to_third"].items()) + " |")
    lines.append("")
    for c, w in wins.items():
        if w:
            lines.append(f"panels the larger share leads at {c}: " + ", ".join(f"{k} {v}/12" for k, v in w.items()))
    stop_text = lambda st: ", ".join(f"{c} {s}%" if s is not None else f"{c} none (a third-to-all slope is missing)"
                                     for c, s in st.items())
    lines.append("the share where marginal share stops beating marginal coverage: " + stop_text(slopes["stops_at"]))
    for name, sp in (spread or {}).items():
        lines.append(f"  at {name}: " + stop_text(sp["stops_at"]) + "; margins " + "; ".join(
            f"{c} " + ", ".join(f"{k} {fmt_margin(v)}" for k, v in m.items()) for c, m in sp["margins"].items()))
    return "\n".join(lines)


def candidate_paths(out_dir: Path, judge: str, fmt: str) -> List[Path]:
    stem = "judge_response_pareto_61" + ("" if judge == "luna" else f"_{judge}")
    return [out_dir / f"{stem}.json", out_dir / f"{stem}_{FORMATS[fmt].replace(' ', '_')}.json"]


def usable_shares(points: Dict[str, dict], model: str, fmt: str, k: int, shares: Sequence[int]) -> int:
    """How many of ``shares`` have the arm's third and all points in a figure JSON's points."""
    try:
        rows = share_rows(points, model, fmt, k, shares)
    except SystemExit:
        return 0
    return sum(1 for r in rows.values() if "third" in r and "all" in r)


def pick_figure_json(candidates: Sequence[Path], model: str, fmt: str, k: int, shares: Sequence[int]) -> Path:
    """The candidate whose points hold the requested format's arms (two or more shares with a third and an all point);
    a SystemExit asking for --figure_json when none does or more than one does (the review of 2026-11-08, § A10: the
    choice was by modification time)."""
    good = []
    for p in candidates:
        if p.exists() and usable_shares(json.load(open(p))["result"]["points"], model, fmt, k, shares) >= 2:
            good.append(p)
    if len(good) == 1:
        return good[0]
    names = ", ".join(p.name for p in candidates)
    if not good:
        raise SystemExit(f"none of {names} holds {model}@{fmt}x<share>k{k} at two or more shares with a third and an all "
                         "point; pass --figure_json")
    raise SystemExit(f"{' and '.join(p.name for p in good)} both hold {model}@{fmt}x<share>k{k}; name one with --figure_json")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge", choices=sorted(MODELS), required=True)
    ap.add_argument("--format", choices=sorted(FORMATS), default="rk_pn", help="the stacking format (default plain)")
    ap.add_argument("--k", type=int, required=True, help="axes a call")
    ap.add_argument("--figure_json", default=None,
                    help="the figure JSON; default the one of judge_response_pareto_61[_<judge>].json and "
                         "judge_response_pareto_61[_<judge>]_<format name>.json in --output_dir that holds the format's arms")
    ap.add_argument("--output_dir", default=str(REPO / "roger/axis_judge_experiments/response_pareto"))
    ap.add_argument("--shares", default="10,15,20,25")
    ap.add_argument("--json", default=None, help="write the rows and slopes here, with provenance")
    args = ap.parse_args(argv)
    shares = [int(s) for s in args.shares.split(",")]
    model = MODELS[args.judge]
    path = Path(args.figure_json) if args.figure_json else pick_figure_json(
        candidate_paths(Path(args.output_dir), args.judge, args.format), model, args.format, args.k, shares)
    result = json.load(open(path))["result"]
    points = result["points"]
    rows = share_rows(points, model, args.format, args.k, shares)
    title = f"{args.judge} {FORMATS[args.format]} k={args.k}, worst X% one axis a call ({path.name})"
    require_reading(rows, title)
    slopes = share_slopes(rows)
    wins = {c: panel_wins(points, model, args.format, args.k, shares, key) for c, key in COVERAGES[:3]}
    spread = {}
    sp = s_spread(result.get("extrapolation_check"))
    if sp:
        for name, s_new in ((f"the smallest s, {sp[0]:.2f}", sp[0]), (f"the largest s, {sp[1]:.2f}", sp[1])):
            r2 = share_rows(rescaled_points(points, model, args.format, args.k, shares, s_new), model, args.format, args.k, shares)
            spread[name] = dict(s=s_new, **share_slopes(r2))
    print(report(rows, slopes, wins, title, spread))
    if args.json:
        payload = dict(schema_version=SCHEMA_VERSION, quality="1 / (1 - mean rho over the variants)", judge=args.judge,
                       model=model, format=args.format, k=args.k, figure_json=str(path),
                       figure_json_choice="--figure_json" if args.figure_json else "by content", rows=rows, slopes=slopes,
                       wins=wins, s_spread=list(sp) if sp else None, under_s_spread=spread)
        Path(args.json).write_text(json.dumps(json_metadata(payload, inputs=[current_file_input(dep_key="producer_script", path=_SCRIPT_PATH),
                                                                               current_file_input(dep_key="figure_json", path=path)],
                                                            title=title), indent=1))
        print(f"wrote {args.json}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
