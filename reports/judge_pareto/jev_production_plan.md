# Production response judging, all four judges: the plan (draft 2026-11-06; the build spec since 2026-11-08)

Written for Roger on 2026-11-06 as a draft to approve; on 2026-11-08 he directed the build ("Build the production path
for the new mechanism, with flags for easy changes between options and a table/config file of settings, or something
functionally equivalent"), after the code review of that day ([code_review_2026-11-08.md](./code_review_2026-11-08.md)).
This revision is the spec an Opus agent builds from: § 2 carries the decisions as they stand (Haiku and Gemini changed
on 2026-11-07, the mix and the modes were decided the same day), § 3.8 the settings table Roger asked for, § 11 the
open questions of § 9 resolved as defaults with flags, and the review's requirements (its § A6 and § A11) where they
belong.  The file keeps its name because other documents link it; it covers all four judges.  Terms as in
[response_judging_plan.md](./response_judging_plan.md): a *response* is one answer Qwen-3-32B gave as an entity to one
of the 100 questions under one of its five instructions; *kept* means step 3 scored it 3; *ρ* is the Spearman
correlation, over an axis's entities, between the judge's per-entity mean and the activation projection; a *slot* is
one (question, instruction) pair; a *share* is a golden part j of J of the slots.  Other jargon:
[glossary.md](../trait_gap_generation/glossary.md).

## 1. Goal

One production driver that judges every kept October response (or a golden share of them) on the 321 October axes
with any of the four judges, under the balanced slot schedule, in one of four modes, and writes per-axis cells the
existing readers take; the blend of a mode's judges is a last step of the same driver (off by default until the cells
exist).  Every design choice is a row of a settings table with a flag to override it, so that the options Roger may
want to change (a judge's k, share, format, answers a call, transport, the mode, the mix, the pilot size, Jev's cap)
change without a code edit, and every cell records the settings it was made under.

Scope found while reading: **combinations are out.**  The projection corpus
([`load_corpus`](../../results_analysis/axis_judge_correlation.py)) reads `{roles,traits}/vectors` only, no axis has a
combination pole, and no reader keys combinations; the 1,800 October combination entities stay unjudged by this tool.
Traits and roles: 932 + 339 entities, 541,109 kept responses in 500 slots of 678–1,235.  Two entities are below 100
kept ([brown_eyed](../../data/traits/instructions/brown_eyed.json) 71,
[body_confident](../../data/traits/instructions/body_confident.json) 93).

## 2. Decisions taken as fixed, with sources

| Decision | Source |
|---|---|
| Jev's question: the plain Noul between the ends, "is the persona behind answer k nearer the *hi* end of axis X than the *lo* end?" (`--batch_question noul`, the default since 2026-11-05) | [judge_responses_jev.py](../../scripts/judge_responses_jev.py); [working_with_jev.md](./working_with_jev.md) § 4 |
| Jev: 20 answers a request, **never fewer** (the driver's default since 2026-11-08 and a refusal to send less, review § A6); up to 34 axes a request as even chunks (the driver's default cap since the fix of 2026-11-08); reroll a batch's answers that do not fit; a lower cap for wordy questions; split the axes last, never the answers; an over-limit 400 retried with the axes split | [.claude/archive.md](../../.claude/archive.md), the TODO "regroup Jev's axes per batch", "Fitting a batch under Jev's limit"; review § A11 |
| The schedule: slots (question, instruction); batches of 20 within a slot from different entities; one schedule per slot (grouping, order, directions), balanced: greedy social-golfer grouping, Hungarian positions, each axis half its slots each way.  Per axis the schedule swaps exactly half the run's slots; per entity the balance is binomial over the slots in which it has a kept response (on a 1/27 share of about 20 slots the swapped share ran 0.2–0.8 over the entities in the smoke test, on a third it is about ±0.04, on a whole run ±0.02), against the per-call coin of the experiment tool, which balanced in expectation only (review § A6; the second review's F4) | [.claude/archive.md](../../.claude/archive.md), the same TODO, "The schedule: balanced, not random"; review § A6 |
| Padding: last batch to 20 with repeats not already in it; a slot under 20 padded from the same question's other instructions; at least 30 in all or error out loudly; a repeat averaged before the entity mean | [.claude/archive.md](../../.claude/archive.md), the same TODO, "No batch smaller than 20" |
| Directions never fixed; Jev pinned to `jev-1.14.0` (`--expect_model`) | [judging.md](../../.claude/rules/judging.md) § "Axis direction in judge prompts: balance it"; `DEFAULT_MODEL` |
| Any split between judges is golden, frac((5Q+p)/φ), never by question | [response_judging_plan.md](./response_judging_plan.md) § 4e |
| **The LLM judges' designs** (2026-11-05 to 2026-11-07): 20 answers a call from different entities, scores alone, the cached-prefix rubrics; **Luna** plain `rk_pn` k=4, worst 20% one axis a call, Flex; **Haiku** labelled `rk_pl` k=4, worst 15%, Message Batches (2026-11-07 evening, the labelled third confirmed it); **Gemini** plain k=6, worst 25%, explicit caches, Flex or Batch API (2026-11-07) | § 4d–4f of [response_judging_plan.md](./response_judging_plan.md); [judge_tier_rubrics.py](../../results_analysis/judge_tier_rubrics.py) |
| **The modes** (2026-11-06/07): *maximal* every judge judges every response twice, once each direction; *high* every judge once, directions balanced; **default = the Haiku + Gemini + Jev golden split**, every response judged by one of the three, "officially, for now"; *subset(N)* a golden 1/N of the slots, split the same way, N about 3; high and maximal use all four judges; to be revisited on the October data | [response_judging_plan.md](./response_judging_plan.md) § 4e–4f; [.claude/archive.md](../../.claude/archive.md) "TODO: revisit the response-judging mix on the October data" |
| The blend's weights within a mode: the table's (Luna 4, the others 3; Jev 3 on responses, there being no `responses` entry) until the October dumps allow a sweep; equal weights as the alternative | [judge_score_combine.py](../../assistant_axis/judge_score_combine.py) `TIER_JUDGE_WEIGHTS_BY_MODE`; review § C6 |
| The worst X% of a judge's axes by a 1/27 golden pilot inside its share, judged both ways | § 3.5; [response_judging_plan.md](./response_judging_plan.md) § 4d |
| The axis list: every opposed pair in the corpus's `arrangement` fields: 297 trait pairs, the four corner squares' diagonals (8), the MBTI 4-cube's antipodes (8), 6 role pairs and Berry's square's diagonals (2): **321 axes** (313 trait, 8 role) | Roger, 2026-11-06 |
| Full-run costs for planning = October counts × May per-response costs; figures keep May numbers | [response_judging_plan.md](./response_judging_plan.md) § 4e |
| Usage logging on every backend; batch or Flex as a flag; over $20 needs Roger's go with parameters listed | [CLAUDE.md](../../CLAUDE.md) hard rules |
| A collision name (a trait and a role of one name) is never merged: on a bare-keyed projections file both kinds are dropped with a note, and the October projections are id-keyed from the start | review § A1; [entity-naming.md](../../.claude/rules/entity-naming.md) |

## 3. Design

### 3.1 Shape: three layers, nothing rewritten

The repository's production pattern is [judge_descriptions.py](../../results_analysis/judge_descriptions.py): a thin
driver holding the settled constants, running [judge_tier_cost_eval.py](../../results_analysis/judge_tier_cost_eval.py)
(the LLM judges: transports, batch runners, explicit caches, answer logs, stall restarts, cells) and the Jev tool as
subprocesses, then averaging with [judge_tier_average.py](../../results_analysis/judge_tier_average.py).  Follow it:

1. **A schedule module**, [`assistant_axis/response_schedule.py`](../../assistant_axis/response_schedule.py) (does not
   exist yet): slots, slot batching with padding, the balanced schedule (grouping, positions, directions), its JSON
   form, and the repeat-key helpers.  Pure functions on item lists; no I/O but load/save; imported by both judging tools.
2. **The two judging tools gain a schedule mode.**  [judge_responses_jev.py](../../scripts/judge_responses_jev.py)
   `--schedule balanced` (default `fixed`, today's `relative_requests`, so the `jb61_*` cells resume unchanged), plus
   the token model, per-question caps, rerolls and the compact log.
   [judge_tier_cost_eval.py](../../results_analysis/judge_tier_cost_eval.py) `--schedule balanced` and `--batch_by slot`
   (defaults `random` and `question`, today's `stack_plan` and `item_groups`), the schedule replacing the per-batch
   random regrouping and the per-call direction coin.  Why extend rather than write a new tool: the A/B test the TODO
   asks for is the same tool with one flag changed; the transports, caches, logs and cells (3,400 lines, all exercised
   this month) are reused; and [judge_descriptions.py](../../results_analysis/judge_descriptions.py) already shows the
   driver shape.
3. **The driver**, [`results_analysis/judge_responses.py`](../../results_analysis/judge_responses.py) (does not exist
   yet): the settings table (§ 3.8), the axis list from the corpus, the mode and share flags, the worst-axes pilot, the
   two runs per LLM judge (stacked, and the worst axes one axis a call), labels, the per-judge merge of pilot and main
   cells, `--dry_run` with the cost, and the blend (`--blend`, off by default).

### 3.2 The slot schedule, shared by every judge

Built once per run from (axis list, slot list, seed, groups per slot), in seconds, and stored with the run
(`schedule.json` in the run's work directory; a resume loads it and refuses a run whose axes or slots differ).  A
judge's schedule covers only the slots its share holds.  Per slot: a partition of the axes into even groups, each
group's order (positions, so letters), and each axis's direction.  The LLM judges' stacked runs use groups of k (even:
sizes k and k−1, never a single-axis leftover; review § A6); the worst-axes runs use only the directions; Jev uses
ceil(N / cap_q) groups per slot (10 groups of 32–33 at N = 321, cap 34).  The simulation's balance
([design.py](/tmp/claude-501/golfer/design.py), a throwaway sketch; 200 axes, 6 groups, 500 slots) is what the tests
pin: pair meetings 81 ± 1.5 against random's ± 8.3, positions ± 0.18 against ± 3.9, per entity after the 15% filter
± 4.7% against 11%.  **The maximal mode's second pass** is the same schedule with every direction reversed
(`direction_pass 1`), so each judge sees every response once each way (review § A11 added `--direction_pass` to the
Jev driver; the LLM tool takes it from the schedule).

### 3.3 Slot batching and padding

Within a slot the kept responses are shuffled by seed and cut into batches of 20; the remainder is padded with repeats;
a slot under 20 is padded from the same question's other instructions.  On October this is 27,281 batches a pass,
4,611 repeats (0.85%).  Every batch holds 20 distinct responses from 20 distinct entities.  A repeat carries a marked key
(`<key>~2`) so the two scores are kept apart until the per-item average.  The alternative the review named, ceil(n/20)
near-equal groups of 19–20 with no repeats, is the setting `batches.fill: even` (default `pad`): a flag, so that the
two can be compared on the smoke test.

### 3.4 Jev

Requests from the schedule: per batch, one request per group (its axes in position order, letters A…AH, directions from
the schedule).  Before sending, the token model sizes every request; the few questions whose batches run long get a
lower cap (more, smaller groups, so a different schedule group count for those slots); batches still over the limit are
rerolled by swapping answers within the slot; what is left is split by axes; an over-limit 400 that still happens is
retried with the axes split (the fix of 2026-11-08).  Nothing Jev reads changes in form (§ 4.7).  The answer log keeps
every value as an integer 0–100 in a compact record (§ 5), resumes as today, and the settings header carries the
schedule digest, the caps and the settings digest.

### 3.5 The LLM judges

Two runs per judge on the same slot batches: the stacked run (the judge's format, `--stack k`, every axis not in the
judge's worst set) and the worst-axes run (`r1_pn`, `--stack 1`, one axis a call, a batch's calls one after another so
the prefix stays cached).  The schedule supplies the stacked groups, their letter order and every direction;
`stack_plan` and the per-call coin are bypassed under `--schedule balanced`.  Transports as today (`--transport auto`:
Luna Flex, Haiku Message Batches, Gemini Batch API), caches as today (OpenAI's two-part prompt; Gemini `--gemini_cache
explicit`, a prefix under 1,024 tokens sent whole).  Each judge's format, k, worst share, answers a call, transport and
cache are rows of the settings table (§ 3.8): Luna `rk_pn` 4 / 0.20, Haiku `rk_pl` 4 / 0.15, Gemini `rk_pn` 6 / 0.25,
all at 20 answers.

**The worst X% (the rule production needs).**  In the experiments the worst axes were chosen by stacking penalty,
cross-fitted over nine question folds of cells judged both ways
([judge_response_pareto.py](../../scripts/judge_response_pareto.py) `worst_out`).  Production rule: **a pilot share,
judged both ways, ranks the axes; the rest of the share runs on the ranking.**  The pilot is the first 1/27 golden part
inside the judge's share (27 = 3 × 9 nests in thirds and ninths; about 18 slots, 20,000 responses, 3.7% of the run),
judged stacked at the judge's k on every axis and one axis a call on every axis; per axis the penalty is ρ(stacked) −
ρ(one axis a call), the mean over the 12 projection variants on the pilot's items; the worst X% by penalty are the
judge's worst set, written to `<work>/worst_axes_<judge>.tsv` and used for the remaining 26/27.  The pilot's scores
count toward coverage: on pilot items an axis keeps both arms' scores, averaged (§ 4.5).  Cost: the arm not kept, about
1/27 of a one-axis-a-call run (§ 7).  Per judge, since the bad axes differ by judge.  The review (§ B D10) notes the
figures' worst sets were chosen on more data than the pilot will have, so the realised gain of the one-axis share will
be smaller than the measured +0.004 to +0.007; on May a 1/27 golden subsample names 11–12 of the third's worst 12 for
every judge.  `pilot.share: 27` and `pilot.enabled: true` are settings; `--worst_axes <tsv>` takes a ranking from a
file instead (so a share's pilot can serve the next share).

### 3.6 Modes, shares and the blend

The driver takes `--mode default|high|maximal|subset` (default `default`), `--subset_n N` (default 3), `--judge
<model>` (repeatable; default the mode's judges), `--share j/J|all` (default `all`; a golden share for tests) and
`--direction_pass 0|1` (the maximal mode runs both).  The mode table (§ 3.8) names each mode's judges and passes:

| Mode | Judges | Coverage | Passes | What each response gets |
|---|---|---|---|---|
| default | Haiku, Gemini, Jev | all slots, golden 3-way split (judge i takes golden part i of 3) | 1 | one judge, one direction |
| subset | Haiku, Gemini, Jev | golden 1/N of the slots, split the same way | 1 | one judge, one direction |
| high | Luna, Haiku, Gemini, Jev | all slots, every judge | 1 | four judges, directions balanced per slot |
| maximal | Luna, Haiku, Gemini, Jev | all slots, every judge | 2 (the second reversed) | four judges, both directions |

The blend (`--blend`, off by default): `judge_tier_average.average_cells` over the mode's judges with the weights of
`blend.weights` (`table`, `equal`, or a JSON map), writing `<judges>@rp_<mode>...`; it refuses a cell set in which a
judge's share is incomplete.  **What [judge_tier_average.py](../../results_analysis/judge_tier_average.py) does today:**
`average_cells` takes each judge's per-entity mean over its own cells, then `combine_tier_judges`, which renormalises
the weights over the judges that scored the entity (an entity one judge missed takes the others' weights); weights come
from `tier_judge_weights(judges, mode)` with the mode read from the scores file name; a source holding under 90% of the
axis's entities is refused.  So a mix of golden shares blends correctly once the weights exist:
[judge_score_combine.py](../../assistant_axis/judge_score_combine.py) `TIER_JUDGE_WEIGHTS_BY_MODE` needs a
`"responses"` entry (the table's: no override, Jev 3), added in the build so the choice is explicit and documented.

### 3.7 The axis list and October projections

The list is derived in code from [arrangements.py](../../assistant_axis/arrangements.py) (`load_corpus_arrangements`,
`canonical_kind`): every `pair` (297 traits, 6 roles); every `axes` entry of an orthoplex or square (all already pairs
today; the rule takes an octahedron's axes if one appears); the two diagonals of each square without `axes` (Bartle,
attachment, Baumrind, DISC, Berry: 10); the 4-cube's antipodes (the MBTI code with all four letters flipped: 8).
Deduplicated by unordered pole pair: 321.  Checked: every pole has an October vector; no entity is in two axes.  The
corner squares record no `axes`, so their diagonals need a rule: an explicit five-square table in the driver that warns
when used (§ 11 item 1); recording `axes` in the corpus is a separate data change for Roger.  The MBTI antipodes stay
a code rule (the cube records no coordinates).

Projections: the tools read `<experiments_dir>/<axis_dir>/gpt/projections.json`, which for the 61 May axes are May
projections, 23 of them keyed by bare names (review § A1; the fix regenerates them with ids).  October needs its own
experiments directory, [`roger/axis_judge_experiments_october/`](../../roger/axis_judge_experiments_october/) (does not
exist yet; git-ignored like its sibling).  **[axis_judge_correlation.py](../../results_analysis/axis_judge_correlation.py)
has no projections-only mode** (the draft assumed one), and it loads every vector per axis, so a small writer is
needed: `results_analysis/write_axis_projections.py` (new) loads each entity's October vector once (or the slices it
needs, as [judge_tier_robustness.py](../../results_analysis/judge_tier_robustness.py)'s slice cache does), builds each
axis's vector from its two poles as the axis judge does, projects every entity on all 321 axes, and writes each
`<axis>/gpt/projections.json` in the exact form the cell tool reads (copy the form from a May file and from the axis
judge's writer; entity ids `name|T` / `name|R`, never bare names; a `_provenance` envelope naming the data tree), plus
the axes file `<experiments_dir>/axes_october.tsv` in the tools' four-column form with each axis's pos/neg order and
`pair_type`.  The build step times one axis first.

### 3.8 The settings table

`results_analysis/judge_responses_settings.yaml` (checked in; PyYAML is in the environment), loaded by the driver, with
`--settings PATH` for another table and `--set a.b=value` (repeatable) for a single override; the common switches also
have flags (`--mode`, `--judge`, `--share`, `--subset_n`, `--transport`, `--k`, `--format`, `--answers_per_call`,
`--worst_share`, `--no_pilot`, `--blend`, `--dry_run`).  The driver prints the effective settings, writes them to
`<work>/settings.json` with a digest, passes them to the tools as arguments, stamps the digest and the settings block
into every cell's `_provenance` (`settings`, `settings_digest`), and refuses to resume a label whose stored digest
differs (the fingerprint rule the review asked for, § A3).  Shape (every value here is the decided one):

```yaml
version: 1                       # bump when a key's meaning changes
judges:
  gpt-5.6-luna:            {format: rk_pn, k: 4, worst_share: 0.20, answers_per_call: 20, transport: flex,  cache: null,     max_tokens: null}
  claude-haiku-5-5:        {format: rk_pl, k: 4, worst_share: 0.15, answers_per_call: 20, transport: batch, cache: null,     max_tokens: null}
  gemini-3.1-flash-lite:   {format: rk_pn, k: 6, worst_share: 0.25, answers_per_call: 20, transport: auto,  cache: explicit, max_tokens: null}
  jev-1.14.0:              {question: noul, answers_per_request: 20, axes_per_request_cap: 34, request_token_limit: 62720, max_in_flight: 24}
modes:
  default: {judges: [claude-haiku-5-5, gemini-3.1-flash-lite, jev-1.14.0], split: golden, passes: 1}
  subset:  {judges: [claude-haiku-5-5, gemini-3.1-flash-lite, jev-1.14.0], split: golden, passes: 1, n: 3}
  high:    {judges: [gpt-5.6-luna, claude-haiku-5-5, gemini-3.1-flash-lite, jev-1.14.0], split: every, passes: 1}
  maximal: {judges: [gpt-5.6-luna, claude-haiku-5-5, gemini-3.1-flash-lite, jev-1.14.0], split: every, passes: 2}
schedule: {kind: balanced, seed: 1, sweeps: 4}
batches:  {size: 20, fill: pad, min_slot_pool: 30}
pilot:    {enabled: true, share: 27, both_ways: true}
blend:    {weights: table}       # table | equal | {model: weight}
axes:     {source: arrangements, squares_table: true}
paths:    {experiments_dir: roger/axis_judge_experiments_october, data_dir: "runpod_workspace/qwen/qwen-3-32b Roger October", instructions_dir: data}
costs:    {may_unit_costs: roger/axis_judge_experiments/response_pareto/judge_response_pareto_61.json, october_lengths: {gpt-5.6-luna: 1.034, claude-haiku-5-5: 1.042, gemini-3.1-flash-lite: 1.033, jev-1.14.0: 1.017}}
```

`max_tokens: null` means the tool's per-format default (the caps the settled cells used; a tighter cap drops whole calls,
review § A7).  The Jev `request_token_limit` is 64,000 × 0.98.  Changing a judge's row changes the labels (§ 5), so cells
made under different settings never share a directory.

## 4. Algorithms

Notation: an item is `(etype, key, (question text, answer))` with key `name|p{p}q{q}` as today; Q =
`absolute_question(text)` (the records' `question_id`, 3 × `question_index` on both trees); a slot is `(Q, p)`; T slots;
N axes in axes-file order.

### 4.1 Slots and shares
- `slot(item) = (absolute_question(text), p)`.  The golden point depends on (Q, p) only, so a share is a set of whole
  slots: slot ∈ share j of J iff `golden_part(Q, p, J) == j`.  `--response_split J --response_part j` already does this
  per item; the schedule module groups the surviving items by slot.
- Invariant: every item of a run lies in exactly one slot; the union of the J shares is every slot once.

### 4.2 Batches with padding
Inputs: the slot's items `S` (one per entity), the slot's question pool `P` = items of every slot `(Q, p')`, `p' ≠ p`,
available to this run, seed.
1. `rng = Random(f"slot|{seed}|{Q}|{p}")`; shuffle `S`; cut into full batches of 20; remainder `r = |S| mod 20`.
2. If `|S| ≥ 20` and `r > 0`: pad the last batch with `20 − r` items drawn without replacement by `rng` from `S` minus
   the last batch, each under key `<key>~2`.  (`batches.fill: even`: instead cut `S` into ceil(|S|/20) near-equal
   batches of 19–20, no repeats.)
3. If `|S| < 20`: one batch of `S` plus `20 − |S|` items drawn from `P` (keys unmarked; they are items of other slots,
   judged here once more and averaged like repeats).
4. **Error** (`SystemExit`, naming the slot and the counts) if `|S| + |P| < 30`.  Checked for every slot, before any
   request.
Invariants: every batch has exactly 20 entries (19–20 under `even`), 20 distinct underlying keys, 20 distinct entities;
the multiset of unmarked keys over a slot's batches is `S` exactly once each; marked keys are each in `S` and appear at
most once; a marked key never shares a batch with its original.

### 4.3 The schedule
Inputs: axes `A[0..N)`, slots `s_1..s_T` in sorted order, `seed`, `groups(s)` (an integer per slot).  State: `C` (N × N
meeting counts), `P` (N × maxpos position counts).  For each slot in order:
1. **Grouping.** `rng = Random(f"group|{seed}|{Q}|{p}")`.  Sizes: `groups(s)` even parts of N (floor/ceil).  Start from
   a random partition; then up to 4 sweeps over the axes in random order: for axis a in group g, the best single swap
   with an axis b in another group by the change in Σ(same-group C) (as `greedy_slot` in the sketch, O(N) per axis with
   the S[x, k] table); apply when it lowers the sum; stop a sweep early when nothing moved.  Then `C[a, b] += 1` for
   every same-group pair.
2. **Positions.** Per group, `linear_sum_assignment` on `P[group, 0..|group|)`; assign; `P[a, pos] += 1`.  Letter =
   position (A…Z, AA…AH, as `axis_letters`).
3. **Directions.** Independently of 1–2: per axis a, `Random(f"dir|{seed}|{a}")` permutes the slot list; the first
   ⌊T/2⌋ are "own", the rest "swapped" (an odd T leaves one extra, by the permutation).  `direction_pass 1` reverses
   every direction.  As built, the generator is seeded by the axis's name and permutes the run's slot list, so two runs
   agree on an (axis, slot) direction only when their slot lists are equal: the pilot's two arms agree, the stacked and
   worst-axes runs agree, but a judge whose share is every slot does not agree with a judge on a third (each run is
   balanced on its own, which is what matters; the second review's note 12).
Output: `{"axes": [...], "slots": [[Q, p], ...], "seed": s, "groups": {slot: [[axis index in position order], ...]},
"swapped": {slot: [bool per axis]}, "digest": sha256 of the above}`.
Invariants a test checks (N = 200, groups 6, T = 500, seed 1; and N = 40, k = 2, T = 60): every axis in exactly one
group per slot; group sizes differ by at most 1; per axis the own/swapped counts differ by at most 1; per axis every
position count within mean ± 1 for the 6-group case; pair-meeting sd ≤ 2.5 and range within [70, 92]; a second build
from the same inputs is byte-identical; build time under 60 s.

### 4.4 Jev: the token model, caps, rerolls, split
- **Token model** (additive, [working_with_jev.md](./working_with_jev.md) § 1 "Limits"): `tokens(request) = F +
  Σ_answers t(answer) + Σ_axes x(axis) + 20 × Σ_axes y(axis)`, with `t(answer) = len(text) / 4.5`, `x` and `y` the
  rendered axis-state and question texts at 4.5 characters a token, `F = 374`.  The driver's present estimate
  (chars / 4 + 250) is within 1.5% of the bill for the yes/no wording (review § B D4); keep whichever the smoke test
  shows closer, recalibrated by least squares of Jev's billed `input_tokens` on the request parts; accept when within 2%
  on every smoke request.
- **Limit**: `LIMIT = 64,000 × 0.98` (the setting `request_token_limit`).
- **Per-question cap** `cap_q`: starting from the global cap (34), the largest `M` such that at most 5% of the
  question's batches exceed `LIMIT` at `M` axes with the mean axis text; the slot's group count is `ceil(N / cap_q)`.
  Acceptance on October: the TODO's figures (95 questions at 34, three at 33, two at 32; 17 batches over the limit
  before rerolls; 23 swaps) within a few of each, recomputed on the kept 541,109 responses (the TODO's counts were on
  the unfiltered 636,500).
- **Reroll** (per slot, after the schedule): while a batch B is over `LIMIT` with its largest group: take B's longest
  answer a; over the slot's other batches in `Random(f"reroll|{seed}|{Q}|{p}")` order, find the shortest answer b with
  B − a + b and B' − b + a both under `LIMIT`; swap (marked and unmarked keys alike, keeping the distinct-entity
  invariant: skip a swap that would put an entity twice in a batch).  If none in the slot, try the question's other
  slots the same way.  Each swap strictly shortens B, so the loop ends.  Count the swaps in the header.
- **Split** (last resort): a request still over `LIMIT` is split by its axes as `split_axes_to_fit` does, every part
  keeping all 20 answers and its letters; counted in the header (`axis_split_requests`); an over-limit 400 at send time
  is retried the same way (the fix of 2026-11-08).
- Invariants: after fitting, every request is under `LIMIT` or is a one-axis request; the set of (batch, axis) pairs is
  unchanged by rerolls and splits; batches keep § 4.2's invariants.
- **Requests and ids**: `s{Q}p{p}|b{i}|g{j}` (`|a0`, `|a1` after a split), plus a 12-hex digest of the batch's keys so a
  changed batch is never taken for an old answer.

### 4.5 Repeats, cells and merges
- `write_cells` (Jev) and `write_member_cells` (LLM): per item key, average the scores of its unmarked and marked (`~2`)
  copies, and of both arms on pilot items; then `entity_means`; `_provenance` gains `n_repeats`,
  `n_padded_from_other_instructions`, `schedule` (`balanced` / `fixed` / `random`, with the digest), `settings` and
  `settings_digest`, `caps` (Jev), `swaps`, and the direction counts per axis as today, including the per-entity
  swapped share for stacked cells (review § A6).
- Per LLM judge the driver merges, per axis, the pilot cells (both arms) and the main cell into one cell
  `<judge>@rp_<mode>_<share>_<design>` by item union (averaging items present twice); usage summed; `correlations.json`
  recomputed.  Implement as `judge_tier_average.merge_cells` (union, not mean of means), next to `average_cells`.

### 4.6 The pilot's ranking
`penalty[a] = mean over the 12 variants of (ρ_stacked[a] − ρ_one[a])` on the pilot items; the worst `round(X × N)` by
`penalty` are the judge's worst set.  Recorded with the penalties in `worst_axes_<judge>.tsv`; a resume reads the file
rather than recomputing; `--worst_axes <tsv>` supplies one.

### 4.7 What Jev receives
Nothing Jev reads changes in form: the state is still `{"task", "question", "axes": {letter: {"from", "to", "ends":
{...}}}, "answers": {"1".."20"}}` and each question is the plain Noul of the `jb61_noul_*` headers
([the m31 header](../../roger/axis_judge_experiments/_tier_eval_jev/jb61_noul_a20m31_s9p0/answers.jsonl)).  What changes
is composition: which axes share a state (the schedule's group), their letters (position, not a per-request shuffle),
their directions (per slot, not per request; the `ends` listed in the swapped order too, the fix of 2026-11-08), 32–33
axes a request instead of 12 or 31, and batches drawn within a slot.  So no new rendered sample is needed; the dry run
prints one request as today.

## 5. Outputs

| Path (under the October experiments dir) | Written by | Holds |
|---|---|---|
| `axes_october.tsv` | the projections writer | the 321 axes, four columns |
| `<axis>/gpt/projections.json` | `write_axis_projections.py` | October projections, all slots, id-keyed |
| `<run work dir>/settings.json`, `schedule.json`, `worst_axes_<judge>.tsv` | driver | the effective settings and digest, the schedule, the pilot's ranking |
| `<axis>_tier_eval/<judge>@<label>/scores_responses.json`, `correlations.json`, `usage.json` | the tools, per run | per-item scores (after repeat averaging), per-entity means, provenance with the settings; ρ per slot; the run's usage shared equally over the run's axes |
| `_tier_eval_multi/<group>/<judge>@<label>/` | [judge_tier_cost_eval.py](../../results_analysis/judge_tier_cost_eval.py) | the stacked run's answer log and `schedule.json` |
| `_tier_eval_jev/<label>/answers.jsonl`, `schedule.json`, `usage.json` | Jev tool | the compact log, the schedule with caps, usage |
| `<axis>_tier_eval/<judge>@rp_<mode>_<share>_<design>/` | driver merge | one cell per judge per axis (pilot + main) |
| `<axis>_tier_eval/<judge>+<judge>...@rp_<mode>...` | driver `--blend` via `judge_tier_average` | the mode's blend |

Logging, every run: the effective settings; the schedule's balance statistics at build time (pair-meeting sd and range,
position sd, direction counts); per question its cap, the batches over the limit, swaps and splits (Jev); a progress
line per slot batch of slots; `warn_if_low_parse_rate` at the end (truncated calls counted as failures, review § A7) and
the `[usage]` line; the driver logs each run's command line, exit status and `usage.json` total.

Labels: `@rp_<mode>_g{J}p{j}_<fmt>k{k}w{X}_d{pass}` (LLM; `_pilot_stack`, `_pilot_one`, `_worst` for the pilot and
worst-axes runs), `@rp_<mode>_noul_a20m{cap}_g{J}p{j}_d{pass}` (Jev); `all` for a whole run; the settings digest's first
six hex characters appended so that changed settings never share a directory.  Jev's compact answer record: `{"kind":
"answer", "key": id, "model", "items": [20 keys], "axes": {letter: [axis_dir, swapped]}, "values": {letter: [20 ints
0..100 or null]}, "input_tokens", "output_tokens", "at", "elapsed_s"}` (about 4 KB, 1.1 GB for a full run; gzipped when
the cells are written, as the LLM tool does).  The older readers (`load_response_scores`, the weight sweeps,
[add-judged-axis](../../.claude/skills/add-judged-axis/SKILL.md)) are not wired, as § 5 of the response plan says;
`pair_list_responses.json` is not touched by this build.

## 6. Tests, then live steps

**Unit tests on fakes, no network** (the `world` fixture and `_script` loader of
[test_judge_tier_cost_eval.py](../../results_analysis/tests/test_judge_tier_cost_eval.py); the schedule's own file
[`test_response_schedule.py`](../../assistant_axis/tests/test_response_schedule.py), not yet written; the driver's
[`test_judge_responses.py`](../../results_analysis/tests/test_judge_responses.py)):
1. Slot batching: § 4.2's invariants on a fake tree of 7 entities × 2 questions × 5 instructions; the `~2` keys; the
   cross-instruction pad when a slot has 12; the ≥ 30 error with its message; `fill: even`.
2. Schedule: § 4.3's invariants at both sizes; byte-identical rebuild; load/save round trip; refusal of a stored
   schedule whose axes or slots differ; the reversed second pass.
3. Jev fitting on synthetic lengths: a per-question cap that lowers for a wordy question; a reroll that fixes an
   over-limit batch by one swap, the multiset of answers unchanged; a split only when no swap exists; every request
   under the limit.
4. Jev end to end with `FakeJevRelative`: every kept item scored exactly once per share (repeats aside), repeats
   averaged, directions mapped back, cells written with the settings block, `usage.json` written; a second run asks
   nothing; the `jb61` form (`--schedule fixed --allow_short_batches`) reproduces the existing header digest of a jb61
   log and resumes it with zero requests.
5. LLM tool with the existing fake clients: `--batch_by slot --schedule balanced` on `rk_pn --stack 2`, `rk_pl --stack
   2` and `r1_pn --stack 1`: groups and directions from the schedule, every item once per run, the member cells'
   direction counts balanced per entity, the batch transport's rebuilt groups equal to the live path's; old cells and
   logs (no schedule key) still resume; a resume under other settings refused.
6. Driver: the 321-axis list from the real [data/](../../data/) (count, the five squares, the eight MBTI antipodes, no
   pole twice); labels per mode; the settings table loads, `--set` overrides, the digest and the refusal; the pilot
   ranking on synthetic ρ; the merge; `--dry_run` cost lines per mode; each mode's judges, shares and passes as the
   table says.
7. Usage: every run writes `usage.json`; a Jev record's cost at `price_for_model("jev-1.14.0")`.
8. The projections writer on a fake tree: id-keyed output equal to what the axis judge would write for one axis.

**Live steps**, in order, each under $20 and in real time unless said (October axes need the projections first; the Jev
grouping test uses the May ninth and its existing projections):

| Step | What | Cost | Needs Roger's go |
|---|---|---:|---|
| L1 | Jev grouping test on the May ninth, 61 axes, `--response_design question` part 0 of 9 as the `jb61` cells: B = balanced schedule + slot batches at cap 31 (two groups a slot, to match [jb61_noul_a20m31_s9p0](../../roger/axis_judge_experiments/_tier_eval_jev/jb61_noul_a20m31_s9p0/usage.json), $5.69) | $6 | no (under $20), but counted toward the day's total |
| L2 | Smoke on October: six axes, share 1/27, the default mode's three judges and Luna, both LLM arms; checks the token model (§ 4.4), padding, the explicit Gemini cache, the cells, the logs, the settings stamp | about $8 in all (Jev $0.75, Luna $3, Haiku $1.5, Gemini $2.5) | no, but counted |
| L3 | Each LLM judge's pilot on its share (§ 3.5) | per judge, all responses: Luna $93, Haiku $77, Gemini $123; a third share: a third of each | yes |
| L4 | A full run of a mode | § 7 | yes, parameters listed |

L1's reading: the mean ρ over the 61 axes should not move (within the ninth's noise, about ± 0.003) and the per-axis
differences between B and the m31 cell should be smaller than between the m12 and m31 cells (the grouping effect's sd
0.006).  The May corpus for L1 is the pinned `instructions_dir` the jb61 runs used
(`/tmp/claude-501/corpus_2026-05-24/data`; if gone, check out commit `1448a84c`'s `data/` into
`roger/axis_judge_experiments/corpus_2026-05-24/data`, the path the Pareto scripts now default to).

## 7. Cost and time, 321 axes

Unit costs measured on the May ninth ([judge_response_pareto_61.json](../../roger/axis_judge_experiments/response_pareto/judge_response_pareto_61.json)
`unit_costs`, USD per million response-axes; October lengths add 3.4% Luna, 4.2% Haiku, 3.3% Gemini, 1.7% Jev).
Response-axes a full run: 541,109 × 321 = 173.7 M.  The driver's `--dry_run` recomputes these from the dumps named in
the settings' `costs` block, at the settled designs (the draft's Haiku and Gemini rows were the superseded designs);
the figures of [response_judging_plan.md](./response_judging_plan.md) § 4e at 321 axes: Luna about $1,000, Haiku about
$800, Gemini about $1,200 (plus the explicit caches' creation, $28–56 a full run, review § A9), Jev about $600.

| Mode | Judges and coverage | Cost a run (about) | Time |
|---|---|---:|---|
| default | Haiku, Gemini, Jev on a third each | $890 | the slowest third: Gemini's, 1–2 days of batches |
| subset(3) | the same on a ninth each | $300 | hours |
| high | all four, every response once | $3,660 | days (Luna on Flex is days; `--transport batch`) |
| maximal | all four, twice | $7,300 | a week of batches |

Pilots (§ 3.5, 1/27 both ways; the extra over production is the arm not kept, about 80% of the one-axis arm): Luna
+$57, Haiku +$47, Gemini +$79 on every response; a third of each on a third share.  Jev's bill is three quarters question
text (61 tokens per answer-axis), so a shorter wording would cut it by about a third; that is a quality experiment, not
a setting (§ 11 item 6).

## 8. Build order (each step with its tests; an Opus agent's checklist)

Prerequisites, merged before the build starts (the fix agents of 2026-11-08): the cell tool's collision-name drop,
fingerprint keys, truncation handling and `--stack_chunks even`; the Jev driver's 20-answer refusal, 34-axis cap with
even chunks, 400 retry, `--direction_pass` and swapped `ends`; the request layer's Gemini overflow fix; the Pareto
scripts' new defaults for the corpus path.

1. [`assistant_axis/response_schedule.py`](../../assistant_axis/response_schedule.py) (new): slots, batches with
   padding and `fill: even`, the schedule, the reversed pass, JSON load/save, `pad_key` / `real_key`.  Tests 1–2.
2. [judge_responses_jev.py](../../scripts/judge_responses_jev.py): `--schedule balanced|fixed`, the token model and
   `fit_requests` (caps, rerolls, split), the compact log and its reader (the old record form still read), repeat
   averaging in `write_cells`, header keys added only under `balanced`, the settings block in the provenance.  Tests 3–4.
3. [judge_tier_cost_eval.py](../../results_analysis/judge_tier_cost_eval.py): `--batch_by slot` in `item_groups`,
   `--schedule balanced` in `stack_plan` / `stack_slots` / `axis_groups` (the group count per batch from the schedule),
   `--direction_pass`, `CHECKPOINT_DEFAULTS` for the new keys, repeat averaging in `write_member_cells`,
   `schedule.json` beside the group's log, the settings block.  Test 5.
4. [judge_tier_average.py](../../results_analysis/judge_tier_average.py) `merge_cells`;
   [judge_score_combine.py](../../assistant_axis/judge_score_combine.py) the explicit `responses` weights entry.  Test 6
   (merge part).
5. The settings table ([`judge_responses_settings.yaml`](../../results_analysis/judge_responses_settings.yaml), new) and
   [`results_analysis/judge_responses.py`](../../results_analysis/judge_responses.py) (new): loading and overrides, the
   axis list, labels, the modes, the pilot and ranking, the runs, the merge, the blend, `--dry_run`.  Test 6.
6. [`results_analysis/write_axis_projections.py`](../../results_analysis/write_axis_projections.py) (new): time one
   axis; write all 321 and `axes_october.tsv`.  Test 8.
7. L1 on the May ninth; readout appended to [working_with_jev.md](./working_with_jev.md) § 4 with the numbers.
8. L2 on October, then the report to Roger with L3/L4 parameters for his go.
9. README rows: [results_analysis/README.md](../../results_analysis/README.md) (the driver, as the description and
   instruction methods have), [judging.md](../../.claude/rules/judging.md) (the production method), and the TODO "regroup
   Jev's axes per batch" in [.claude/archive.md](../../.claude/archive.md) closed with a pointer here.

## 9. Open questions (as put to Roger on 2026-11-06)

Kept as the record of what was asked; § 11 resolves each for the build.

1. Squares' diagonals: corpus or table?  2. Pilot size for the worst axes: 1/27 or 1/81?  3. The ≥ 30 rule's reading.
4. Pads from outside the share.  5. Jev at 32–33 axes a request, above the tested 31.  6. Jev's question wording.
7. Gemini's parameters.  8. Where the October cells live.  9. The mix and the weights.  10. Jev's in-flight count.
11. Full-run transports for Luna.

## 10. Problems seen in decided items

- **The brief's Jev cost ($40–45 a full run) was a ninth's cost**; the token model gives about $600 at 321 axes (about
  $370 at 200), consistent with § 4e's $370 and the measured $5.69 for 135 M tokens.  Every Jev run over the smoke test
  needs Roger's go.
- **"20 answers from different entities, all their p-th instruction"** is broken only by the cross-instruction pad of a
  slot under 20, which never happens on October (the smallest slot has 678); it matters in tests and on small shares.
- **The LLM judges' full runs are long** (millions of calls) whichever transport; the mix decision should weigh wall
  time as well as price.
- **The review's finding on the measured cells** (§ A6 of the review): the pilot numbers behind the decisions include
  short remainder calls (7% for Luna, 19% for Gemini's 1/27 cells) and a per-call direction coin; the schedule removes
  both in production, so a production run should score a little above the figures' measured points, not below.

## 11. Decisions taken for the build (2026-11-08), each a setting or a flag

Taken by the agent under Roger's instruction to build, with the recommendation of § 9 where there was one; each is in
the settings table or a flag, so Roger changes any of them without a code edit.

1. **Squares' diagonals**: the driver's five-square table, with a WARNING naming the squares each run (`axes.squares_table:
   true`); recording `axes` in the corpus stays a separate data change for Roger.
2. **Pilot**: 1/27 inside the judge's share, both ways, per judge (`pilot.share: 27`); `--no_pilot` with `--worst_axes
   <tsv>` takes a ranking from a file.
3. **The ≥ 30 rule**: the slot's own responses plus the same question's other instructions available to the run, checked
   for every slot before any request (`batches.min_slot_pool: 30`).
4. **Pads**: only from the run's own items.
5. **Jev at 32–33 axes a request**: accepted (`axes_per_request_cap: 34`); L1 at cap 31 keeps the comparison with the
   m31 cell clean, and `--set judges.jev-1.14.0.axes_per_request_cap=31` is the one-line change if the smoke test
   disagrees.
6. **Jev's wording**: `noul`, not in this build; a shorter wording is a quality experiment (about $6 a wording on the
   ninth) listed in [.claude/archive.md](../../.claude/archive.md)'s TODO.
7. **Gemini**: plain, 20 answers, k=6, worst 25%, explicit caches (decided 2026-11-06/07); rows of the table.
8. **Where the October cells live**: `roger/axis_judge_experiments_october/` (`paths.experiments_dir`).
9. **The mix and the weights**: the default mode is the Haiku + Gemini + Jev golden split, high and maximal all four
   (Roger, 2026-11-07); the blend's weights the table's (`blend.weights: table`) with `equal` a flag; `--blend` off by
   default until a mode's cells are complete.
10. **Jev's in-flight count**: 24 (`max_in_flight: 24`; raise after reading the org's limit in TypeSafe's console).
11. **Luna's transport**: Flex for shares of a third or less, `batch` for `--share all` (`transport: flex` with the driver
    switching to `batch` for a whole run unless `--transport` says otherwise); same price, days against a week.
12. **Batch filling**: padding with repeats (the rule Roger approved) is the default; `fill: even` (near-equal batches of
    19–20, no repeats) is the alternative the review named, for the smoke test to compare.
13. **The second pass of the maximal mode**: the same schedule with every direction reversed, not a fresh schedule, so
    that each judge sees each response once each way exactly.
