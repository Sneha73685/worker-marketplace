# The Signal Deck — Worker Marketplace research console

A read-only research instrument over the Worker Marketplace pipeline. It
renders data; it never computes a new model, metric or result.

```bash
npm install
npm run dev        # http://localhost:5173
npm run build      # tsc -b && vite build
npm run lint       # oxlint
```

Live stages read the demo backend (`python -m demo.app` from the repo root,
port 8000). Its base URL comes from `VITE_DEMO_API_BASE` in `.env`
(override per machine in `.env.local`). With the backend down, live panels
show a local error with Retry; every other control keeps working.

## Marketplace: the customer view

`/marketplace` is a read-only, customer-facing view of the live demo world
— not a stage of the chain (not in `app/stages.ts`'s `ALL_STAGES`), shown
with `shell/CustomerHeader` instead of the pipeline rail. A customer's
service request is matched to the closest simulated request
(`marketplace/matchRequest.ts`; the page says so), and that request's live
recommendations appear as customer-readable worker cards — profile, served
rating, price, and "Why they fit" points from observable worker facts, not
model explanations. It reads `/api/tasks` and `/api/ranking/<id>` only and
never falls back to fixtures. Task state is the chain's own: the `task` URL
param, carried by `useLiveTask` (the Marketplace never auto-picks a
request). Technical details stay in the Workbench: each card's Inspect link
opens `/ranking?task=…&worker=…`, and a small developer footer links to
Candidates, Ranking, Exposure, Behavior (this request) and Evaluation,
Inference (pooled). A research demonstration — "Request worker" sends
nothing.

## Structure: the canonical research chain

| # | Stage | Route | Data | Primary instrument |
|---|---|---|---|---|
| 00 | Brief | `/brief` | live + README (static) | chain index, primary recommender, lineage, research record |
| 01 | World | `/world` | live `/api/world`, `/api/workers` | world identity, worker table |
| 02 | Candidates | `/candidates` | live `/api/tasks`, `/api/ranking/<id>` | W(q) size distribution, pool × feature matrix |
| 03 | Ranking | `/ranking` | live (+ B0/B1 fixture tab) | M10HistoryLGBMRanker vs B0 ladders, rank shift |
| 04 | Exposure | `/exposure` | live `/api/exposure/<id>` (+ B0/B1 fixture tab) | M10/B0 would-show ranking vs actual logged exposure, 2×2 partition |
| 05 | Behavior | `/behavior` | live `/api/exposure/<id>` (+ B0/B1 fixture tab) | observed funnel with step drop-off, worker journey |
| 06 | Evaluation | `/evaluation` | live `/api/evaluation` (+ B0/B1 fixture tab) | M10/B0 rank-1 support, IPS/SNIPS on one scale (DR not computed live) |
| 07 | Inference | `/inference` | live `/api/inference` (+ B0/B1 fixture tab) | M10/B0 support, paired bootstrap Δ = M10 − B0 with interval (live: no histogram; DR not compared) |
| 08 | Experiments | `/experiments` | fixture, B0/B1 | seed-first run log, seed → metric small multiples |

Pre-redesign URLs (`/overview`, `/ranking-lab`, `/exposure-observatory`,
`/behavior-lab`, `/policy-evaluation`, `/statistical-inference`,
`/experiment-lab`) redirect, keeping their query string.

Exposure and Behavior read the live world's actual logged baseline_v1
exposure and observed outcomes (live tab, the default; the source tab is
the `source` URL param), with the six-task B0/B1 fixture as an explicit
secondary tab. Evaluation's live tab reads `/api/evaluation`: M10 and B0
evaluated by the Python evaluator as deterministic rank-1 target policies
(`model_top1_at_rank1`, IPS/SNIPS) over the live world's test split.
Inference's live tab reads `/api/inference`: the paired task-level bootstrap
comparison M10 − B0 from `evaluation/significance.py`, shown as an estimate,
interval and standard error with no histogram (the bootstrap resamples are
not exposed). The backend serves no experiment data, so that stage (and the
fixture tabs) stay B0/B1 fixtures and each states once:
*“Primary recommender M10HistoryLGBMRanker is not evaluated on this
fixture. Comparison shown: B0 vs B1.”*

## Source layout

```
src/app/          App, router (stage routes + legacy redirects), stages.ts (the chain), theme
src/shell/        AppShell, PipelineRail, TopBar (<900px), StageFrame, Workbench, StageStepper
src/state/        useStageParams (typed URL state), StageContext (carried task/worker only)
src/ui/           primitives: Panel, Inspector, DataTable, Tabs, SegmentedControl, EntityPicker,
                  SelectableList, KeyValueList, Readout, StateTag, Provenance, Disclosure, Term, …
src/instruments/  hand-rolled SVG/CSS instruments (no chart library) — see its README
src/stages/       one folder per stage
src/marketplace/  the Marketplace customer view (MarketplaceView, WorkerCard, signals)
src/lib/api/      THE data boundary — see its README
src/lib/hooks/    useResource, useMediaQuery, useOverflowFocusable
src/lib/format/   number / id / feature formatting
src/lib/derive/   quantile, min/median/max, lookups, terminal stage, nearest fixture task
src/styles/       tokens.css (3-tier design tokens), global.css, breakpoints.ts
```

## Interaction contract

- **URL is state.** Task, worker, model, estimator, view and similar
  selections are search params: they survive reload, back/forward and
  sharing. Worker-level selections replace history; task/model/view push.
- **Context follows the reviewer.** A task picked on one stage opens the
  next stage on it. A live task on a fixture stage is never silently
  swapped: the mismatch is stated and the nearest fixture task offered.
- **Stages remember their state.** Rail, top-bar and stepper links return
  to each stage's last query string (display, view, estimator, order,
  filters …). If the carried task changed meanwhile and the stage accepts
  that source (`carries` in `app/stages.ts`), only `task` is replaced and
  `worker` cleared. A carried fixture task never switches Ranking into its
  B0/B1 fixture view — that view is only ever an explicit choice. Exposure
  and Behavior follow the carried task's source instead: a live task carried
  along the live chain reopens their Live tab even if Fixture was
  remembered, and a fixture task chosen on a Fixture tab keeps the next one
  on Fixture.
- **Select here, read there.** Selection updates the sticky Inspector
  beside the instrument (≥1200px), a push drawer that narrows the
  instrument instead of covering it (900–1199px), inline (600–899px) or a
  bottom sheet capped at 55% of the viewport (<600px).
- **Keyboard first.** Collections are one tab stop with arrow keys
  (APG listbox/radio/tabs/combobox); Enter selects, Escape clears/closes.
- **Failure is local.** A failed live request degrades one panel with the
  backend's message and Retry; controls never unmount.
- **Motion is continuity only** (connector draw, inspector swap, drawer),
  120/200/280ms, collapsed under `prefers-reduced-motion`.

## Visual doctrine

Dark-first with full light parity; IBM Plex Sans (UI), JetBrains Mono
(every number, ID, seed, feature name), Source Serif 4 roman (research
questions only); hairlines, 2–3px radii, 8px rhythm; no gradients, glass
or decorative charts; nothing below 12px. Semantic accents each carry one
meaning — signal (model / target policy), uncertainty (propensity, CI,
bootstrap), bias (exposure divergence) — plus structural and error.
Interaction (focus/selection/hover) uses its own neutral tokens.
Provenance (LIVE / FIXTURE / UNAVAILABLE), inclusion and lifecycle are
carried by shape + text first. Uppercase mono is reserved for provenance
keys.
