# `components/instrument`

Shared visualization primitives for the research console — "The Signal
Deck." Plain SVG and CSS only; no chart library. Data volumes here are
always per-task or per-seed scale, never large enough to earn a
dependency (canonical-architecture.md §34's anti-overengineering
discipline extends to the frontend).

Rules every primitive in this folder follows:

- `--color-structural` for diagram lines, axes and gridlines — never a
  semantic accent (`--color-signal` / `--color-uncertainty` / `--color-bias`)
  used decoratively.
- Status is never color alone: a filled vs. dashed-outline shape (see
  `StatusMarker`) carries the distinction, with text or an accessible
  name alongside it.
- Dashed strokes are reserved for counterfactual/hypothetical traces —
  once that primitive exists, nothing else may borrow the pattern.
- Numeric values, IDs and axis labels use `--font-mono`, always.
- Every primitive respects `prefers-reduced-motion` for any transition
  it owns, on top of the global collapse in `styles/global.css`.

**Implemented so far:**
- `StatusMarker` — the shared implemented/not-built glyph (Overview).
- `StructuralFlow` — the causal research-flow diagram (Overview).
- `ReadoutStrip` — generic label/value instrument strip, used by every
  task-context header since (originally generalized off ProvenanceBar's
  visual language without touching ProvenanceBar itself).
- `Ladder` / `LadderPair` — one model's rank ladder, and the paired
  side-by-side + model-tabs + selection-connector composition (Ranking Lab).
- `TaskSelector` — promoted here from `pages/ranking-lab/` once Exposure
  Observatory needed the identical task-picking pattern; moved, not
  duplicated.
- `SegmentedControl` — small exclusive-choice control (model select,
  per-task ↔ pooled). Same visual grammar as `LadderPair`'s internal model
  tabs, kept as its own primitive rather than reaching into `LadderPair`.
- `ExposureLadder` — the evolution of `Ladder` for "model intent vs. actual
  exposure": a model's full ranking (every candidate, real rank, top-N
  boundary marked) beside exposure's own ordering, linked by a
  measured (not hardcoded) connector for the selected candidate. The
  four-way partition's marker shapes (filled disc / hollow ring / heavy
  double-ring / faint dot) are exported (`ExposureMarker`) for reuse by
  any detail panel that needs the same vocabulary.
- `PropensityStrip` — a population's propensity distribution (p01/p50/p99
  plus one optionally-highlighted exact value) on its natural 0–1 support.
  `--color-uncertainty` throughout — never an implication that the number
  itself is uncertain, only that it's a support/probability dimension.
- `BehaviorFunnel` — the observed customer-behavior cascade (Behavior Lab).
  Six real stages, not the seven a first read of the cascade docstring
  might suggest: `evaluation/funnel_metrics.py`'s `funnel_depth` has no
  separately-observable "examined" level, so this component doesn't
  invent one. Bar width always ships with the same numbers spelled out in
  text (count, rate over exposed, rate from the previous stage) — the
  geometry reinforces the numbers, it never stands in for them.
  `--color-signal` throughout ("observed path"), never green/red.
- `BehaviorJourney` — one worker's realized stage checklist, exported
  alongside a screen-reader summary sentence. An observed record, never a
  probability; "exposed, no observed interaction" is its own honest row
  state, not a row of dashes indistinguishable from "hasn't loaded yet."
- `EstimatorReadout` — one estimator's row (name, estimand, fraction or
  additive notation, point estimate, normalization label, support
  fraction) within the shared Estimators panel (Policy Evaluation). Never
  an isolated card — three of these share one bordered panel, and the
  panel controls its own edge via each row's `isLast` prop rather than a
  CSS `:last-child` guess across component-module boundaries. An
  `unavailableReason` state replaces the estimate with a plain
  explanation (DR for a non-booking reward) — never a fabricated 0.
- `SupportStrip` — "how much evidence do we actually have?", shown before
  any estimator value. A thin `MetricReadout` composition; effective
  sample size is always labeled "under inverse-propensity weighting,"
  never "number of observations."
- `EstimateScale` — IPS/SNIPS/DR plotted together on one shared number
  line. The domain is computed from the actual values plus the estimand's
  natural range, never a fixed [0,1] window — a marker landing outside
  the shaded natural-range band is shown at its true position, never
  clipped or rescaled to hide an unstable, low-propensity-dominated
  estimate.
- `ConfidenceInterval` — a bracket/range for a bootstrap CI plus a
  visually distinct point-estimate marker on a shared domain (Statistical
  Inference) — never an error bar bolted onto a KPI card. `compact` drops
  numeric end-labels for the estimator-selection strip, where the number
  is already printed as text beside it; full mode is the primary
  bootstrap instrument's own numeric readout. `--color-uncertainty` for
  the bracket, `--color-signal` for the point, `--color-structural` for
  the optional zero line — never a significance color (no red/green, no
  stars). Always `aria-hidden` — the caller owns the real text
  equivalent.
- `BootstrapDistribution` — the primary Statistical Inference visual: a
  paired-task bootstrap replicate distribution, binned into a fixed
  number of columns (never smoothed into an invented density curve —
  every bar reflects real backend replicate output, see
  `lib/mock-data/significance.ts`), with a zero reference line and a
  `ConfidenceInterval` baseline sharing the same domain so their
  horizontal positions are directly comparable. Renders its own
  screen-reader-friendly summary sentence and a neutral "spans zero" /
  "lies above/below zero" caption — never "significant," never a
  p-value. A SNIPS-only NaN-replicate note (count + reason) appears only
  when `nanReplicateCount > 0`, and those replicates are never plotted as
  if they were zero.

**Page-local, not promoted here:** `TargetPolicyLane` and
`TaskSupportMatrix` (`pages/policy-evaluation/`) — the static
target/logged/reward node diagram and the per-task support table are
specific to Policy Evaluation's own record shape; nothing else needs
them yet, promote them the day a second screen does (the same rule
`TaskSelector` followed). Rating-distribution and drop-off-transition
displays exist too (`pages/behavior-lab/`), kept page-local for the same
reason. `PolicyComparisonHeader`, `EstimatorStrip`, `TaskComparisonTable`
(`pages/statistical-inference/`) follow the identical rule — each is
shaped around that screen's own paired-comparison record, not a general
pattern yet. `ExperimentManifest`, `RunTicker`, `ExperimentTrace`
(`pages/experiment-lab/`) follow it too — the manifest's EXPERIMENT/
WORLD/MODEL CONFIGS/SWEEP/ABLATION sections and the ticker's run-row shape
are specific to `experiments.run_single`'s and `simulator.config_loader.
resolve_experiment_config`'s actual return shapes (see
`lib/mock-data/experimentLab.ts`), not a generalized "run log" or
"parameter manifest" primitive — promote them the day a second screen
needs the identical shape, not before. `RunTicker` does reuse `Ladder`'s
row-button visual grammar (always-visible list, one selected row,
`data-selected` + left-border treatment) without extracting a shared
base component — the two rows' content shapes (rank/worker/score vs.
run/seed/model/metric) differ enough that a shared abstraction would cost
more than it saves right now.
