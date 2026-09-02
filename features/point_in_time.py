"""
features/point_in_time.py

The single shared point-in-time aggregation engine (canonical-architecture.md
Section 14): every interaction-derived feature and its smoothing prior,
computed as a function of an explicit `as_of` timestamp (always the scored
task's own `posted_at`), filtering `interactions` strictly to rows before it
(Section 19: "use only interactions rows with posted_at < t ... never any
row from q itself, never anything at or after t").

PURE, EXPLICIT-INPUT DESIGN: this module performs NO file I/O of any kind --
no `pd.read_parquet`, no path/store access. `simulator.persistence` is
forbidden to `features/` (enforced by tests/test_no_leakage_imports.py,
`SIMULATOR_INTERNALS` includes `simulator.persistence`), and even where a
package isn't mechanically forbidden, the architecture's own data-flow
(experiments/ loads observable parquet tables, then calls into features/)
means this module simply never needs to read anything itself -- every
function here takes already-loaded observable DataFrames as plain
arguments, exactly like `simulator.behavior_model.run_cascade` and
`simulator.replay.replay_funnel` already do for the simulator side of the
codebase.

`interactions.parquet` does NOT carry `posted_at` (that's a `tasks.parquet`
column, Section 5) -- every function below OWNS the join against
`tasks[["task_id", "posted_at"]]` internally, rather than trusting a caller
to have pre-joined it correctly. This closes off a leakage-shaped footgun
at the API level: there is no way to call a function here with an
incorrectly-joined frame that silently skips the `as_of` filter.

TEMPORAL RULE, STRICT: an interaction contributes to a feature at
`as_of=t` only when its OWNING TASK's `posted_at < t` -- strictly less
than, never `<=`, never a split boundary, never "now," never a global
dataset cutoff. The cutoff is always the owning task's `posted_at`, never
`completed_at`/`booked_at`/the rating's own timestamp -- an earlier task
whose completion happens to finish late (after some other task's `as_of`)
still counts, because what matters is when the customer POSTED the task
that produced this interaction, not when the interaction's outcome chain
eventually resolved.

Split-independence follows for free from this rule: `as_of` is anchored to
each scored task's own `posted_at`, never to `split.parquet`'s
train/val/test boundaries (Section 20) -- this module never reads or
accepts a split label at all, so there is no code path by which split
assignment could influence a computed value.

FORBIDDEN AS A FEATURE SOURCE (Section 19, restated for this module
specifically): `rank_position`, `policy_id`, any hidden-state or
suitability field, and any interaction timestamped at or after the scored
task. None of these are read by any function here -- `smoothed_reputation`
below reads exactly `interactions.worker_id`, `interactions.booking_outcome`,
`interactions.rating`, and `tasks.posted_at` (joined by `task_id`).

PROVISIONAL CALIBRATION CHOICE (canonical-architecture.md Section 32 names
"the category-level smoothing constants" among the behavior/feature
numeric values explicitly left open for implementation -- Section 15's own
table entry for `smoothed_reputation` specifies only the SHAPE, "shrinkage
toward as_of-filtered global prior," not a literal formula or numeric
strength): `smoothed_reputation` uses a standard Bayesian/Laplace shrinkage
estimator --

    smoothed_reputation(w, t) = (sum_ratings(w, t) + k * global_prior(t))
                                 / (n_ratings(w, t) + k)

-- with `k = SHRINKAGE_PRIOR_STRENGTH` a fixed pseudo-count (how many
"phantom" average-rated completions a brand-new worker is implicitly
credited with), mirroring the same "simple, interpretable, round base-10
constant" discipline already used elsewhere in this codebase (e.g.
hidden_state.CUSTOMER_TRAIT_CONCENTRATION,
behavior_model.MAX_COMPARISON_CANDIDATES). This formula is well-defined at
n=0 WITHOUT a special-case branch: substituting n=0, sum=0 collapses
algebraically to exactly `global_prior(t)` -- the same "no special-casing,
the required behavior falls out of the shape itself" discipline
behavior_model.py's own probability functions already follow.

`global_prior(t)` itself is computed only from eligible (completed,
as_of-filtered) ratings across ALL workers -- never an unconditional
full-dataset mean, which would leak future information into an early
task's prior (Section 19). `GLOBAL_PRIOR_FALLBACK` (the scale midpoint, 3.0
on the canonical 1-5 rating scale, Section 5) is used only in the
degenerate case where there are zero eligible ratings anywhere in the
supplied data as of `t` -- a model-agnostic, leakage-safe default that does
not depend on knowing anything about the hidden rating-generation
calibration (behavior_model.RATING_BASE is explicitly NOT reused here --
features/ must never depend on a value that only exists to calibrate the
hidden generative process).
"""

import pandas as pd

# PROVISIONAL CALIBRATION CHOICE (see module docstring): pseudo-count
# strength of the shrinkage-toward-global-prior estimator.
SHRINKAGE_PRIOR_STRENGTH = 10.0

# PROVISIONAL CALIBRATION CHOICE (see module docstring): fallback prior when
# there are zero eligible ratings anywhere as of `t` -- the rating scale's
# own midpoint (Section 5: rating is an int 1-5), not derived from any
# hidden generative-process constant.
GLOBAL_PRIOR_FALLBACK = 3.0


def _eligible_completed_ratings(
    interactions: pd.DataFrame,
    tasks: pd.DataFrame,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    """
    The single shared point-in-time join+filter step every rating-based
    feature in this module builds on: `interactions` joined to
    `tasks[["task_id", "posted_at"]]` (owned here, never trusted to a
    caller), filtered to `booking_outcome == "completed"` (the only rows
    with a populated `rating`, Section 5) AND `posted_at < as_of` (strict,
    Section 19). Returns just the two columns downstream aggregation needs:
    `worker_id`, `rating`.
    """
    joined = interactions.merge(
        tasks[["task_id", "posted_at"]], on="task_id", how="left",
    )
    eligible_mask = (joined["booking_outcome"] == "completed") & (joined["posted_at"] < as_of)
    return joined.loc[eligible_mask, ["worker_id", "rating"]]


def smoothed_reputation(
    interactions: pd.DataFrame,
    tasks: pd.DataFrame,
    worker_ids,
    as_of: pd.Timestamp,
) -> pd.Series:
    """
    Canonical-architecture.md Section 15, row 7: worker reputation shrunk
    toward the as_of-filtered global prior. Vectorized -- scores every
    worker in `worker_ids` (a candidate set for one task) in one call, using
    exactly the SAME `as_of`-filtered global prior for all of them (Section
    19: the prior itself is as_of-filtered, computed once, never per
    candidate).

    Parameters
    ----------
    interactions : DataFrame with at least worker_id, task_id,
        booking_outcome, rating columns (the canonical observable
        interactions schema, Section 5) -- already loaded by the caller
        (experiments/), never read from disk here.
    tasks : DataFrame with at least task_id, posted_at columns (the
        canonical observable tasks schema) -- already loaded by the caller.
        Used only to look up each interaction's OWNING task's posted_at;
        this function owns that join internally.
    worker_ids : any iterable of worker_id strings -- the candidates being
        scored for one task. May contain a worker with zero eligible prior
        completions (cold start, handled without a special case -- see
        module docstring).
    as_of : pd.Timestamp -- the scored task's own posted_at. Never a split
        boundary, never "now."

    Returns
    -------
    pd.Series indexed by worker_id (same order as `worker_ids`), named
    "smoothed_reputation".
    """
    worker_ids = list(worker_ids)
    eligible = _eligible_completed_ratings(interactions, tasks, as_of)

    if len(eligible) == 0:
        global_prior = GLOBAL_PRIOR_FALLBACK
    else:
        global_prior = float(eligible["rating"].mean())

    per_worker = eligible.groupby("worker_id")["rating"].agg(["sum", "count"])

    values = []
    for worker_id in worker_ids:
        if worker_id in per_worker.index:
            worker_sum = float(per_worker.loc[worker_id, "sum"])
            worker_count = float(per_worker.loc[worker_id, "count"])
        else:
            worker_sum = 0.0
            worker_count = 0.0
        values.append(
            (worker_sum + SHRINKAGE_PRIOR_STRENGTH * global_prior)
            / (worker_count + SHRINKAGE_PRIOR_STRENGTH)
        )

    return pd.Series(values, index=pd.Index(worker_ids, name="worker_id"), name="smoothed_reputation")
