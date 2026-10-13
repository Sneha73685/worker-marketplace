# Worker Marketplace

A controlled synthetic environment for studying recommendation and ranking
under partial observability — exposure bias, selection bias, stochastic
customer behavior, counterfactual policy evaluation, and reproducible
experimentation — implemented as a from-scratch two-layer simulator plus a
research pipeline (ranking → exposure → behavior → policy evaluation →
statistical inference), a suite of experiment milestones built on top of
that pipeline, and a companion visual research console, **The Signal Deck**,
backed by a thin read-only Flask demo API.

This is a single-person, implementation-focused research project, not a
production marketplace, not a commercial recommender, and not a claim of
solved recommendation bias. It exists to demonstrate clear problem
definition, working end-to-end implementation, and honest evaluation of a
specific, well-scoped question — not to ship a product.

The authoritative architecture specification is
[`canonical-architecture.md`](canonical-architecture.md); this README
summarizes it and states, precisely, what is actually implemented in this
repository today. Where the two disagree on implementation status, this
README reflects the repository as inspected — `canonical-architecture.md`
itself is a frozen *design* document and is not edited here.

## Project purpose

A synthetic worker marketplace centered on AI-assisted worker ranking and
recommendation. The simulator generates its own ground truth (hidden worker
competence/reliability, hidden customer preferences, a hidden true
suitability score `S(w, q)` for every worker/task pair) and then studies
what happens when a ranking model — which can only see the *observable*
half of that world — decides who gets shown to whom.

Core marketplace entities:

- **workers** — hidden competence/reliability plus an observable profile
  (declared category, price, experience, verification, bio text, etc.).
- **customers** — hidden preferences driving stochastic behavior.
- **tasks** — posted by customers, each defining a candidate pool.
- **candidate pools `W(q)`** — the workers eligible to be considered for a
  given task at all (join-date, category/bridge-skill eligibility,
  distance-within-service-radius), computed from observable data only.
- **interactions / funnel** — the observed examination → view → contact →
  booking → completion → rating cascade that runs over whoever was exposed.

Three questions follow from that setup:

- **Oracle / match-quality**: how well does a model's ranking correlate
  with true (hidden) suitability?
- **Observed funnel**: what booking/completion/rating behavior does a
  model's ranking actually produce, replayed through the same stochastic
  customer-behavior cascade?
- **Exposure / selection**: who gets seen at all, and how does that differ
  from who *should* be seen — and what can be estimated about a
  counterfactual ranking policy from data logged under a different one?

## Architecture

Canonical dependency direction (`canonical-architecture.md` §4), with
exactly one sanctioned back-edge:

```
config → simulator → data → features → models → evaluation → experiments → runs
                                                      ↑
                                        evaluation → simulator.replay  (sanctioned back-edge only)
```

- `simulator/` is the only package that constructs or reads hidden state.
- `features/` reads only `data/observable/` and `config/` — never hidden
  state.
- `models/` consumes only feature frames — never raw stores.
- `evaluation/` may read `data/ground_truth/` itself (oracle/exposure
  tracks) and is the only other package permitted to call into
  `simulator` — and only `simulator.replay.replay_funnel`, never
  `simulator.hidden_state`/`suitability`/`world_builder` directly.

This boundary is enforced mechanically (`tests/test_no_leakage_imports.py`
statically scans for forbidden imports, 9/9 checks passing), not by
convention alone.

`demo/` sits outside this pipeline as a read-only **adapter/presentation
layer**: it orchestrates existing `simulator`/`features`/`models`/
`experiments` calls to serve one fixed, already-cached demo world over
HTTP. It computes nothing the rest of the pipeline doesn't already
compute, and the leakage test also mechanically restricts which
`simulator` symbols it may import.

## Recommender

The project's recommender work progressed through several stages, each
building on the last:

- **B0 (nearest-first)** — zero-parameter baseline, sorts candidates by
  `distance_ratio` only.
- **B1 (weighted heuristic)** — fixed, hand-set linear weights over seven
  observable features (`config/model/b1_weights.yaml`).
- **Booking-reward models** (`reward_booking.py`, `naive_booking_ranker.py`,
  and related) — logistic-regression booking-probability models trained on
  exposure-selected, reward-labeled data.
- **M10_HISTORY feature set** — B1's exact seven features plus two
  history-derived features, `completion_rate` and
  `contact_booking_conversion` — identified as the strongest variant of a
  feature-group ablation over the booking-reward model family.
- **`M10HistoryLGBMRanker`** (`models/m10_history_lgbm_ranker.py`) — an
  LGBMClassifier trained on the M10_HISTORY feature set, otherwise held
  identical (same target, same exposure-selected training population, same
  scoring convention) to the logistic-regression M10_HISTORY control it was
  built to compare against.

**`M10HistoryLGBMRanker` is the project's current, selected demo
recommender** — it is what `demo/app.py` fits and serves, and it is the
model the project's most recent, most rigorous evaluation chain (M17–M24)
is built around. This is a statement about implementation progression and
evaluation history, not a claim that it is universally optimal; `B0` is
still computed alongside it in the demo, purely as an existing, honest
baseline for comparison.

Additional deferred model stubs (`m2_a.py`, `m2_b.py`, `m3_lightgbm.py`,
`m4_debiased.py`) remain in `models/` as placeholders for research-ladder
milestones (`canonical-architecture.md`'s own M2/M3/M4 vocabulary) that
this project's actual progression (M8–M24) superseded rather than pursued
in that original order.

## Simulator

- **Synthetic world generation** — hidden worker/customer/task state is
  generated first (competence, reliability, preferences, true suitability
  `S(w, q)`); only a defined observable subset of it is ever emitted to
  `data/observable/`. `data/ground_truth/` holds the hidden side, readable
  only by `simulator/` and, for the oracle/exposure tracks specifically,
  `evaluation/`.
- **Observable vs. hidden state separation** — enforced by directory-level
  separation plus the mechanical import-boundary test; no hidden column
  ever lives inside `data/observable/`, and no observable aggregate
  (reputation, completion rate, conversion rate) is ever baked as a stale
  static column — these are always computed fresh, point-in-time, from
  `interactions`.
- **Candidate filtering** — `simulator/candidate_filter.py` computes each
  task's candidate pool `W(q)` deterministically from observable data only
  (no RNG).
- **Exposure / logging** — `simulator/exposure_policy.py` implements the
  canonical `baseline_v1` logging policy: a deterministic heuristic ranking
  mixed with a uniform-random branch (an epsilon-mixture, not
  Plackett-Luce), producing exact, recoverable logged propensities.
- **Customer interaction funnel** — a stochastic examination → view →
  contact → booking → completion → rating cascade runs over whoever was
  exposed, producing `funnel_depth`, `booking_outcome`, and `rating`.
- **Deterministic RNG / reproducibility** — a world's identity (`world_id`)
  is a content hash of `(world_seed, resolved world config, taxonomy
  content, zones content)`; the same four inputs always resolve to the same
  cached world. Exposure and replay draw from task-keyed RNG namespaces
  that are model-identity-independent, so the same task can be replayed
  under different models as a genuinely paired comparison.

The recommender never sees hidden state directly — only what the
simulator emits to `data/observable/` and what `features/` derives from
it.

## Evaluation

`evaluation/` implements the full evaluation stack used across the
project's experiments:

- **Oracle ranking metrics** (`oracle_metrics.py`) — does a model's full
  ranking over `W(q)` align with an explicit, task-level oracle value
  (true hidden suitability, or an expected-booking oracle built
  elsewhere)? Includes NDCG- and Kendall's-tau-style correlation metrics,
  always scored against the full candidate pool, never the
  exposure-truncated one.
- **Funnel metrics** (`funnel_metrics.py`) — observed booking/completion/
  rating outcomes actually produced by a ranking, replayed through the
  logged cascade.
- **Exposure metrics** (`exposure_metrics.py`) — exposure/propensity
  diagnostics: who was actually shown, and under what logged propensity.
- **IPS / SNIPS** (`ips.py`) — ordinary and self-normalized inverse
  propensity scoring, estimating a target policy's value from data logged
  under `baseline_v1`.
- **Doubly robust evaluation** (`dr.py`) — adds a fitted reward-model
  correction term on top of IPS (booking reward only, via
  `models/reward_booking.py`).
- **Paired/bootstrapped significance** (`significance.py`) — paired,
  task-level percentile bootstrap confidence intervals around the
  *difference* between two target policies' estimated value. No p-value is
  computed anywhere in this module, and no significance-threshold claim is
  made by this project.
- **Policy evaluation assembly** (`policy_evaluation.py`, `harness.py`) —
  ties ranking, exposure, and interaction data together into the estimator
  inputs above.

All three off-policy estimators require the target action to have been
genuinely *supported* (logged at the target rank); an unsupported task
contributes zero to IPS/DR and is dropped from SNIPS's ratio. None of this
identifies a causal effect on its own — it is an off-policy value estimate
under logged data, with the usual overlap and propensity-specification
caveats.

## Experiments

`experiments/` and `runs/` contain the project's executed experiment
history — `runs/` holds persisted artifacts (`report.json` and related
output) from each milestone that has actually been run, including `m10`,
`m10_history_lgbm`, `m11`, `m13_b`, `m14_b`, the `m17`–`m24` capacity/
exposure milestones, and several earlier validation and ablation runs.

The recommender progression (B0 → B1 → booking-reward models →
M10_HISTORY → `M10HistoryLGBMRanker`) is summarized above under
Recommender; `experiments/run_single.py` and `run_multi.py` are the
orchestration layer that produced those `runs/` artifacts, evaluating each
`(world_seed, model_config)` cell through the existing, unmodified
evaluation machinery.

**Worker-capacity investigation (M17–M23).** A multi-milestone
investigation into whether a worker-capacity signal — and a capacity
feature derived from it — meaningfully changes ranking behavior. The
capacity mechanism was validated and the capacity feature was demonstrably
used in the tested regime, but the evaluation did not establish a
statistically distinguishable improvement in oracle ranking. The
investigation was therefore closed rather than extended; M23 is a
synthesis milestone that assembles the final research record from the
M17–M22 artifacts, not a new result.

**Exposure-bias characterization (M24).** A model-free, diagnostic-only
characterization of the canonical `baseline_v1` logging policy — what it
actually exposes, and what selection that induces in the observed
interaction data. It characterizes candidate-pool geometry, exposure
coverage, exact-rank propensity, propensity/exposure concentration,
position-dependent funnel outcomes, and an oracle-only hidden-suitability
diagnostic (using ground truth for diagnostic purposes only, never fed to
a model). It fits no model and computes no IPS/SNIPS/DR estimate — it is a
description of the logging policy's own behavior, not a causal experiment
comparing policies.

## Demo

The demo is a thin, read-only presentation layer over the existing
pipeline — it computes nothing that isn't already implemented and tested
elsewhere in this repository.

Run the backend and the frontend in two terminals, backend first.

**Backend (Flask):**

```bash
source .venv/bin/activate
python -m demo.app
```

Serves at `http://localhost:8000`, to loopback clients only (any other
client address or `Host` header is refused). `demo/app.py` is a Flask app
run by Flask's own development server (`app.run(port=8000)`); it is not an
ASGI app, so `uvicorn` is neither a dependency nor a valid way to start it.
It needs no environment variables; optional ones are `MARKETPLACE_DB_PATH`,
`MARKETPLACE_RANKING_STRATEGY` and `MARKETPLACE_DEV_ENDPOINTS` (see
`docs/marketplace.md`). The backend loads one fixed, already-cached demo
world (`world_seed=301`, one of the project's own canonical seeds) and fits
`M10HistoryLGBMRanker` once at startup (or at the first research request if
the app is started another way), and serves the research routes read-only
from that in-memory context. The marketplace routes (`/api/marketplace`)
read and write the marketplace's own SQLite database. It is for local
development only and must not be exposed to a network. It never
writes to `data/` or `runs/`, and never touches hidden-state modules
beyond the one sanctioned `simulator.candidate_filter` import (mechanically
enforced by `tests/test_no_leakage_imports.py`).

Available endpoints:

```
GET /health
GET /api/world
GET /api/tasks
GET /api/workers
GET /api/ranking/<task_id>
GET /api/exposure/<task_id>
GET /api/evaluation?reward=booking|completion|rating
GET /api/inference?reward=booking|completion|rating
```

`/api/evaluation` evaluates M10 and B0 as deterministic rank-1 target
policies with IPS and SNIPS over the test split; `/api/inference` is the
paired task-level bootstrap comparison M10 − B0 of that evaluation. Neither
computes DR.

**Frontend (The Signal Deck):**

```bash
cd frontend
npm install
npm run dev
```

Serves at `http://localhost:5173`, and reads the backend at the URL in
`VITE_DEMO_API_BASE` (`frontend/.env`, default `http://localhost:8000`).

`frontend/` is a React 19 + TypeScript + Vite app with two surfaces: the
Marketplace (customer and worker screens over the marketplace's own
records) and the Research Workbench, a visual presentation layer over the
pipeline. `/` redirects to `/marketplace`; unknown paths go to `/brief`, the
Workbench's entry point.

**Marketplace — `/marketplace`, `/marketplace/requests`,
`/marketplace/worker-inbox`, `/marketplace/worker-profile`,
`/marketplace/sign-in`.** A local-development product layer on the
marketplace's own SQLite records (`marketplace/`, `/api/marketplace`), not
on simulated research tasks. Customers and workers sign up and sign in; a
signed-in customer creates a service request, gets recommended workers
(ranked by the research app's trained `M10HistoryLGBMRanker` by default, or
the B1 heuristic), requests one and can cancel. The requested worker
accepts or declines in the Worker Inbox, then completes the job. Customers
see their own request history; workers edit their own profile and set
their availability (Marketplace M7). Customers rate their completed jobs
once (a 1–5 score and an optional comment), and only the rated worker sees
that rating, in their past jobs (Marketplace M9); ratings never affect
ranking. Cards show public profile facts only — no scores, no ratings, no
model explanations. There are no payments. Since Marketplace
M6 every request's lifecycle is kept in an append-only event ledger, and
`python -m marketplace.outcomes --db-path …` prints a read-only,
descriptive outcome report by model version. It must stay on loopback.
`docs/marketplace.md` is the full specification: API, authorization,
security controls, the ledger, the report and its limitations.

**Research Workbench.** The research chain, one route per stage:

| # | Stage | Route | Data |
|---|---|---|---|
| 00 | Brief | `/brief` | live `/api/world` + static README-derived lineage |
| 01 | World | `/world` | live |
| 02 | Candidates | `/candidates` | live |
| 03 | Ranking | `/ranking` | live, with a B0/B1 Fixture tab |
| 04 | Exposure | `/exposure` | live, with a B0/B1 Fixture tab |
| 05 | Behavior | `/behavior` | live, with a B0/B1 Fixture tab |
| 06 | Evaluation | `/evaluation` | live, with a B0/B1 Fixture tab |
| 07 | Inference | `/inference` | live, with a B0/B1 Fixture tab |
| 08 | Experiments | `/experiments` | fixture only |

Live stages show the real `M10HistoryLGBMRanker` beside the real `B0`
baseline from the backend above; Live is each stage's default tab. The
Fixture tabs and the Experiments stage read authored B0/B1 fixtures through
`frontend/src/lib/api/` instead — the backend serves no experiment data —
and every panel states which source it shows (LIVE / FIXTURE). With the
backend down, live panels show a local error with Retry rather than
falling back to fixtures. `frontend/README.md` has the per-stage detail and
the legacy-URL redirects.

## Testing

Validated state as of Marketplace M9 (run on the M9 working tree before
its commit, on top of `3779377`):

- **4058 Python tests passing** (`pytest tests -q`, 101 test files under
  `tests/`).
- **Marketplace and leakage tests: 1986 passing**
  (`pytest tests/test_marketplace_*.py tests/test_no_leakage_imports.py`);
  the leakage suite (`tests/test_no_leakage_imports.py`, 9 tests) mechanically
  enforces the architecture boundaries above.
- **Frontend unit tests passing**: 786 Vitest tests in 20 files
  (`npx vitest run`).
- **Frontend TypeScript and Vite production build passing**
  (`npm run build`, which runs `tsc -b`); the existing large-chunk warning
  remains.
- **1 pre-existing oxlint warning, 0 errors** (`npm run lint`) — a
  `react(only-export-components)` fast-refresh warning in
  `src/app/theme.tsx:80`, which exports both the `ThemeProvider` component
  and its `useTheme` hook.
- **Marketplace M9 browser checks: none performed yet.** Covered only by
  the automated tests above, and **not yet verified in a browser**: a
  customer rating a completed request; a customer revisiting a saved
  rating; a worker viewing a rated completed job; and a network
  interruption or lost rating response, confirming no duplicate POST is
  sent automatically.
- **Marketplace M8 browser check, by hand** — verified: the consent panel
  shows the worker's current profile phone, and dismissing it leaves the
  request pending without sending an accept request. **Not yet verified in
  a browser** (covered only by the automated tests above): a successful
  acceptance with the customer's and worker's disclosures; recovery when
  the phone changes during consent; completed and cancelled job history;
  network-failure, backend-outage and session-loss recovery; and the
  legacy acceptance without contact sharing (needs a safe pre-ledger
  fixture).
- **Live backend smoke test** — `demo/app.py` serving real responses on
  every endpoint above to the frontend's live stages; last run for the
  research-console release, not repeated for Marketplace M6–M9.

These are the counts as of this release; treat them as the validation
snapshot at release time, not a hard-coded invariant — they will change as
the test suite grows.

## Reproducibility

- **World seed** controls the synthetic world's realization (worker/
  customer/task generation, exposure randomization, behavior draws) —
  independent of any model.
- **Model seed** is a required, validated per-model-config field; it is
  threaded through to stochastic learners (e.g. `M10HistoryLGBMRanker`'s
  `random_state`) and is inert only for the zero-parameter/fixed-weight
  models (B0, B1).
- **World identity** (`world_id`) is a content hash of `(world_seed,
  resolved world config, taxonomy content, zones content)` — the same
  four inputs always resolve to the same cached world, never regenerated.
- **Replay** (`simulator/replay.py`) draws from an RNG namespace that is
  *model-identity-independent*, so replaying the same task under different
  models is a genuinely paired comparison.
- Executed runs persist their artifacts under `runs/<name>/` (world/model
  identity, per-seed results, and a `report.json`); the `m8`–`m24` names
  in `runs/` are each one such persisted, reproducible artifact.

Environment setup:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```

There is no standalone world-generation CLI in this repository — worlds
are generated on demand (and cached by `world_id`) by whichever entry
point requests them, such as `demo/app.py`'s `acquire_world` call or the
`experiments/run_single.py`/`run_multi.py` orchestration functions.
`experiments/run_single.py`'s own test file (`tests/test_run_single.py`)
shows the exact shape of a hand-constructed `world_config`/`model_config`
pair if you want to call it directly; `experiments/run_multi.py` is the
harness that runs a small `world_seeds × model_configs` cartesian set
through the same real evaluation machinery and persists each cell's result
under `runs/`.

Frontend commands (from `frontend/package.json`):

```bash
cd frontend
npm install
npm run dev      # development server
npm run build    # tsc -b && vite build
npm run lint     # oxlint
npm test         # vitest run (unit tests)
npx tsc -b       # typecheck only
```

## Repository structure

```
worker-marketplace/
├── canonical-architecture.md   # frozen architecture spec — authoritative
├── requirements.txt            # backend Python dependencies (incl. flask, lightgbm)
├── config/                     # taxonomy.yaml, zones.yaml; world/, model/, experiment/ configs
├── simulator/                  # hidden+observable generation, candidate filter, exposure policy, behavior cascade, replay
├── data/                       # generated worlds: observable/, ground_truth/, cache/
├── features/                   # point-in-time feature engine, per-model feature-set contracts
├── models/                     # Ranker implementations — B0, B1, booking-reward models, M10HistoryLGBMRanker (current primary)
├── evaluation/                 # oracle/exposure/funnel metrics, IPS/SNIPS/DR, paired bootstrap significance
├── experiments/                # run orchestration (run_single, run_multi) and executed milestones (M8–M24)
├── runs/                       # persisted run artifacts from executed experiments
├── demo/                       # Flask app: read-only research routes (M11) + the marketplace routes — python -m demo.app
├── marketplace/                # product layer: SQLite store, accounts, hiring, lifecycle event ledger, outcome report
├── docs/                       # marketplace.md — the marketplace product layer's specification
├── tests/                      # pytest suite (96 files, 3754 tests)
└── frontend/                   # The Signal Deck — Marketplace (customer + worker screens) + research workbench (stages 01–07 live, Experiments fixture-backed)
```

## Design language, briefly

The Signal Deck is a dark-first "quantitative observatory" instrument
panel, not a generic dashboard: 8px spacing rhythm, 1–3px radii, no
gradients or glassmorphism, IBM Plex Sans for UI text, JetBrains Mono for
every seed/ID/score/propensity, Source Serif 4 reserved for each screen's
research-question statement only. Three semantic colors are fixed and
never reused decoratively — signal (model/target policy), uncertainty
(confidence intervals/bootstrap/propensity), bias (exposure divergence/
selection effects) — plus a structural color for axes/gridlines and an
error color for actual errors only. The full design system lives in
`frontend/src/styles/tokens.css` and `frontend/README.md`; this section is
a pointer, not a specification.

## Project status

This is a completed implementation cycle, not an ongoing product build:

- The simulator, feature pipeline, model layer, and evaluation stack
  (oracle, funnel, exposure, IPS/SNIPS/DR, paired bootstrap significance)
  are all implemented and tested, with import-boundary enforcement backing
  the architecture's leakage guarantees.
- `M10HistoryLGBMRanker` is the project's current, selected demo
  recommender, arrived at through an explicit progression (B0 → B1 →
  booking-reward models → M10_HISTORY → LightGBM) and evaluated through
  the M17–M24 milestone chain.
- The worker-capacity investigation (M17–M23) and exposure-bias
  characterization (M24) are both complete and closed; no structural
  implementation blocker remains open from either.
- The demo backend and The Signal Deck's World, Candidates, Ranking,
  Exposure, Behavior, Evaluation and Inference stages are wired together
  and verified against a live data contract; Experiments and the explicit
  Fixture tabs are honestly fixture-backed, not silently presented as live.
- 3754/3754 Python tests and the 9/9 leakage suite pass, alongside a
  passing TypeScript/Vite frontend build.

This is not a production-ready marketplace, not a state-of-the-art
recommender system, and not a claim that `M10HistoryLGBMRanker` is
universally optimal — it is the project's selected recommender given the
implementation and evaluation work actually done here. Sweeps, ablations
beyond what M8–M24 already ran, and multi-seed aggregation beyond
`run_multi.py`'s existing cartesian harness remain future work, not
partially-working features.
