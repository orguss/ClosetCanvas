# Evaluation

Closet Canvas is evaluated in two places. The offline benchmark runs recommender policies
against simulated users whose true utility is known. The pilot serves the learned
recommender and a uniform random baseline to people using the local app, and compares
their rankings and one survey answer. Results are in `docs/benchmark-results.md`.

## Offline benchmark

### Simulated users

A simulated user has one or more latent anchors, drawn as random catalog items. The true
utility of an item for that user is the sum of:

- the largest cosine between the item's embedding and the user's anchors;
- one random effect per `department` level and one per `clothing_type` level (normal,
  scale 0.3), drawn per user;
- a per-item nuisance term (normal, scale 0.2), fixed by `nuisance_seed` and shared by all
  users;
- in `configs/benchmark-drift.yaml` only, a bonus of 0.3 on every `jacket`.

The embeddings are image-only (ADR 0001), so the metadata and nuisance terms are part of
the truth that the learner cannot read from the embedding.

The user ranks a slate by utility divided by the persona's temperature plus Gumbel noise,
then swaps adjacent items with the persona's swap probability.

| persona | anchors | temperature | other |
|---|---|---|---|
| stable | 1 | 0.05 | |
| evolving | 1 | 0.05 | after each round, each anchor is mixed 9:1 with a fixed random direction and renormalized |
| narrow | 1 | 0.01 | |
| diverse | 3 | 0.1 | |
| noisy | 1 | 0.5 | adjacent swap probability 0.2 |
| learner_drift | 1 | 0.01 | run with the jacket bonus |
| two_mode | 2 | 0.05 | |

With `onboard: true` the user sees the app's 9-product onboarding template and picks the 3
items with the highest true utility. That is an oracle choice, so onboarding results are an
upper bound (ADR 0010). The centroid of the picks is the anchor for `anchor_retention`.

### Units and policies

A unit is one (seed, user index) pair within a persona. It fixes the anchors, the user's
noise seed, the recommender seed and the per-user effects. Every policy runs every unit,
so policy differences are paired per unit. `configs/benchmark.yaml` runs 200 users for each
of 5 seeds (1,000 units per persona) for 30 rounds, with the policies random, greedy,
linucb and btucb.

The random policy draws its candidate pool and its slate uniformly from the eligible
catalog. The learned policies retrieve a 100-item pool by preference and build the slate
by MMR with diversity weight 0.15. No policy shows a product more than twice, and the
learned policies lower a product's score by 0.5 per earlier showing. Benchmark slates are
the argmax (temperature 0) unless a config sets `temperature`; the served default is 2.0.

### Metrics

Per round:

- `regret`: the best utility in the whole catalog for that user at that round, minus the
  best utility among the shown items. The reference is the same for every policy, and
  regret is never negative.
- `pairwise_accuracy`: on a fixed probe set (the first 200 catalog items), the share of
  item pairs that the learned preference orders as the true utility does.
- `recovery_cosine`: the largest cosine between the learned preference and any anchor.
- `anchor_retention` (onboarding on): the share of shown items whose cosine to the
  onboarding centroid reaches the 10th percentile of the catalog's cosines to it. A uniform
  draw scores about 0.9.
- `drift`: mean cosine of the slate to the previous round's top-ranked item.
- `unchanged`: the user's ranking equals the displayed order.
- `mean_utility` and `tau` (Kendall tau of the shown order against true utility).

Pairwise accuracy and recovery use the preference the slate was built from, so a round's
own feedback is held out.

Per unit: coverage (distinct items shown over the run, divided by the catalog size),
intra-list diversity, and the first round whose mean utility reaches 0.5. Almost every
policy reaches 0.5 in round 1, so that last figure carries no information.

The primary outcome is cumulative regret: the sum of `regret` over rounds 1 to 30.

### Statistics

In each persona the benchmark compares every policy with random, and adds linucb − greedy,
btucb − greedy and btucb − linucb. Each comparison takes the per-unit difference in
cumulative regret and reports a paired percentile bootstrap 95% interval (10,000
resamples) and a two-sided bootstrap p-value, floored at 1/10,001. Holm correction runs
across every comparison in the run: 30 with four policies and five personas.

### Running

```bash
uv run --locked python scripts/run_benchmark.py configs/benchmark.yaml --workers 16
```

The runner writes `results/benchmark-<first 12 characters of the config digest>/`, which
git ignores:

- `summary.json`: the comparisons, and per policy and persona the mean cumulative regret,
  coverage, diversity, round-30 retention, drift and share of unchanged rankings;
- `manifest.json`: the git SHA (with `-dirty` when `src`, `scripts` or `configs` have
  uncommitted changes), the config and catalog digests and the seeds;
- `rounds.npz`: every per-round metric for each policy and persona, including pairwise
  accuracy and recovery.

The result is the same for any `--workers` value. Runs kept in the repository are copied to
`docs/results/`.

| run | command | kept in |
|---|---|---|
| onboarding series | `scripts/run_benchmark.py configs/benchmark-onboard.yaml` | `docs/results/onboarding-series/` |
| learner-drift and two-mode scenarios | `scripts/run_benchmark.py configs/benchmark-drift.yaml` | `docs/results/drift-baseline/` |
| repeat penalty | `scripts/sweep_repeat_penalty.py <catalog dir>` | `docs/results/repeat-penalty-sweep/summary.json` |
| serving temperature | `scripts/run_temperature_sweep.py <catalog dir>` | `docs/results/temperature-sweep/summary.json` |
| learner fixes | `scripts/run_drift_sweep.py <catalog dir>` | `docs/results/drift-sweep/summary.json` |
| sensitivity points | `scripts/run_ablations.sh`, then `scripts/summarize_ablation.py` | `docs/results/ablation/summary.txt` |

The catalog directory is `data/embeddings/embeddinggemma2_1k_v1`. Each sweep script holds
its selection rule:

- Repeat penalty: the lowest mean regret among penalties whose repeat share is at most 5%.
  It chose 0.5.
- Serving temperature: on the grid 0 to 2.0, the largest temperature whose round-30 regret
  is within 0.3 of temperature 0 and whose round-30 retention is not lower. It chose 2.0,
  the top of the grid.
- Learner fixes (prior strength, step cap, no-change weight), each varied alone against a
  baseline at the chosen temperature: a variant passes a scenario when its round-30
  retention gain is positive with Holm-adjusted p < 0.05 and its round-30 regret rises by
  at most 0.3. The script changes no default.
- Sensitivity points (`configs/ablation/`) change one parameter, with 100 users, seed 1 and
  the personas stable, diverse and noisy. They have no intervals; differences below about
  0.3 are treated as noise.

### Limits

- The truth is simulated. Results test the learning loop, not real taste.
- The metadata and nuisance terms are modeling choices. A method that wins here may lose
  on real data.
- Pairwise accuracy is measured on catalog items, so it shows generalization over the
  catalog and says nothing about held-out user ratings.

## Pilot

### Setup

Start the app with `make pilot` (`docs/pilot-runbook.md`). It sets, for that run:

- `CC_ARM_MODE=ab`: each session is `learned` or `random`, from an HMAC-SHA256 of the
  session ID keyed by a salt that lives only in server memory. The split is about 50/50,
  and an assignment cannot be recomputed from the log or after a restart.
- `CC_DISPLAY_ORDER=ab`: independently, each session shows its slates in `model` order
  (the policy's rank) or `random` order (a seeded shuffle of the same five products). The
  hash input is `display:` plus the session ID, so this split is independent of the arm.
- `CC_SIM_ENABLED=false`: the Simulator page and its API are off.

`make dev` keeps the app defaults, `learned` and `model`, so it runs no split.

The arms:

- `learned`: BT-UCB over a 100-item pool ranked by the session's preference, with the
  showing cap of 2 and the repeat penalty of 0.5. The first slate of a session is the
  argmax. Later slates sample from a softmax over the MMR-adjusted scores at
  `CC_TEMPERATURE` (default 2.0).
- `random`: pool and slate drawn uniformly from the eligible catalog. Its preference is
  still updated from the rankings.

In both arms the tester first answers Men, Women or Prefer not to say. Men or Women filters
every slate of the session. Next the tester picks 3 of 9 products from a fixed template,
which seeds the preference (the random arm's slates ignore it), and then ranks slates of
five. A session settles after two consecutive rankings that keep the displayed order, and
ends on Stop or after 30 rankings. At the end the tester sees their latest ranking and answers "How
well do these 5 match your taste?" (1 to 5), or skips.

### Evaluation log

The app appends to `data/local/evaluation/`; testers are told what it holds in
`docs/pilot-data-notice.md`.

- `rounds.jsonl` has one `round` line per ranked slate: a keyed session hash, arm, policy
  name and version, round number, displayed and ranked product IDs (in displayed order),
  predicted scores, `no_change`, pool size, repeat count, a hash of the preference vector,
  stop reason, display order, temperature (0 for the argmax first slate, the configured
  value for a sampled slate, null for the random arm) and timestamp.
- `rounds.jsonl` also has one `stop` line per stopped session: session hash, arm, rounds,
  reason and timestamp.
- `surveys.jsonl` has score, arm and timestamp. It has no session hash, so a survey answer
  cannot be joined to its session's rounds or display order.

The session hash uses a per-run salt, so sessions cannot be linked across server runs. The
log holds no selection probabilities: each slate stores them in session data, which Stop
deletes. It holds no department and no onboarding picks.

### Analysis

```bash
uv run --locked python scripts/analyze_pilot.py --evaluation-dir data/local/evaluation --since <pilot-start>
```

Each comparison is a difference of means between two groups, with a percentile 95%
interval and a two-sided p-value from 10,000 bootstrap resamples of each group drawn
independently (seed 0).

| outcome | one value per | difference |
|---|---|---|
| `survey_score` (primary) | survey answer | learned − random |
| `rounds_to_settle` | settled session: the round that completes the first two consecutive unchanged rankings | learned − random |
| `repeat_share` | session: repeated slots after round 1 over all slots after round 1 | learned − random |
| `no_change_rate` | session: unchanged rankings over rounds | learned − random |
| `favourite_carryover` | session: share of rounds whose displayed set holds the previous round's top-ranked product | learned − random |
| `display_no_change_rate` | learned-arm session | random − model display order |
| `display_rounds_to_settle` | settled learned-arm session | random − model display order |

The display-order comparisons use the learned arm only, because the random arm's order is
already a uniform draw. A comparison with fewer than two values in a group is dropped. Holm
correction runs across the comparisons that remain: up to seven, including the primary.

Under model order, a tester who accepts the shown order counts as "no change", which can
inflate `no_change_rate` and `rounds_to_settle` (ADR 0007). The display-order comparisons
measure that effect, and the survey does not depend on it.

The script applies these exclusions:

- With `--since`, rows timestamped before it and rows with no timestamp are dropped. The
  value needs a UTC offset (`2026-12-22T09:00:00+00:00`); without one the script stops with
  an error. Without `--since`, every row counts.
- A round logged twice, which happens when the server fails between the log write and the
  session update, counts once.
- `rounds_to_settle` leaves out sessions that never settled; `repeat_share` and
  `favourite_carryover` leave out round 1.

It does not:

- require a minimum number of sessions or surveys;
- count skipped surveys, which leave no record;
- leave out surveys from sessions with no ranked round, or sessions that never stopped;
- adjust for department, which is not logged;
- skip malformed records: a survey whose arm is not `learned` or `random` is ignored, and a
  round record with another arm, or without a field an outcome reads, stops the script
  with an error.

The output is JSON: the cutoff, the session and survey counts, each comparison with its raw
and Holm-adjusted p-values, and the arm comparisons skipped for lack of data. `--output`
also writes it to a file.

`scripts/dry_run_pilot.py` writes a synthetic log with a known survey effect and checks
that the analysis interval covers it.

### Limits

- Simulator results say nothing about people; only the pilot does.
- The log has no propensities, so the learned arm has no off-policy estimate. The
  randomized learned-versus-random comparison is the evidence.
- Session data is deleted at Stop, so every tester starts cold and early rounds carry the
  cold-start cost.
- The department filter is not logged, so results cannot be split by it.
