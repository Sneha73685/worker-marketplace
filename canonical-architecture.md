---
name: canonical-architecture
description: FROZEN canonical implementation architecture for Worker Marketplace — the single authoritative reference superseding all prior architecture-draft turns. Locked/Calibration/Implementation-detail classification throughout.
type: project
---

Approved and FROZEN (Sept 2026). This document consolidates and supersedes the three prior architecture-pass turns (initial draft, consistency audit, final resolution pass). Where this document's wording differs from anything said in those earlier turns, THIS document governs. See also all prior topic files for upstream design rationale ([[scope-decisions]], [[simulator-design]], [[taxonomy-design]], [[geography-design]], [[data-generation-strategy]], [[recommendation-task-definition]], [[baseline-model-ladder]], [[evaluation-experiment-design]], [[feature-engineering-design]], [[algorithm-library-selection]]).

Status: ARCHITECTURE FROZEN. No implementation exists yet. Any change to a LOCKED item below requires explicit re-approval before implementation proceeds.

# 1. Purpose and scope

Worker Marketplace is a single-person, implementation-focused demonstration project: an independent reimplementation of an earlier undergraduate project (BharatWorks), reframed so that a technically strong recommendation/matching system is the point and the marketplace is a thin demonstration context around it. It is not production infrastructure, not a commercial product, and not a research-grade platform. Optimize for: clear problem definition, good system design, meaningful ML implementation, a working end-to-end demo, proper experimentation/evaluation, reproducibility, explainability, reasonable code quality. Do not optimize for: production-scale infrastructure, microservices, Kubernetes, distributed systems, real payments/escrow, production auth/security, real-time streaming, complex deployment, commercial-grade marketplace polish, or UI/UX beyond what's needed to demonstrate the recommender.

The core technical object is an India-informal-services-flavored two-layer simulator (hidden latent suitability + observable customer-behavior funnel) that generates its own ground truth, against which a four-stage model ladder (B0 naive, B1 hand-crafted, M2 semantic, M3 learned hybrid, M4 conditional debiased) is evaluated across three independent tracks (oracle match-quality, observed funnel, exposure/cold-start).

# 2. Architectural principles

- **Physical observable/hidden separation is a hard invariant**, enforced by directory separation and a static import-boundary test — not by column-naming convention.
- **Point-in-time correctness is absolute**: every interaction-derived feature and its smoothing prior uses only interactions strictly before the scored task's own `posted_at`.
- **Same generated worlds/seeds are reused across every model** for paired comparisons — only the ranking function differs per seed.
- **Oracle-vs-funnel is a permanent methodological split, not a convenience**: funnel-depth labels are described as an "observed relevance signal/proxy," never as a measurement of true suitability. Oracle-test evaluation is a final, one-time check per frozen configuration, never a tuning signal.
- **No customer personalization**: the recommendation unit is task → ranked workers (formulation A), locked.
- **Anti-overengineering discipline applies throughout**: no database, no GIS stack, no experiment-tracking platform, no distributed training, no production serving, no deep neural recommender architecture (§34 has the full rejected list).

# 3. Repository/package structure

```
worker_marketplace/
  config/{taxonomy.yaml, zones.yaml, world/*.yaml, model/*.yaml, experiment/*.yaml}
  simulator/
    hidden_state.py, worker_gen.py, customer_gen.py, task_gen.py
    suitability.py, candidate_filter.py, exposure_policy.py
    behavior_model.py          # run_cascade(), shared by generation and replay
    replay.py                  # the ONLY simulator symbol evaluation/ may import
    world_builder.py, config_loader.py, persistence.py
  data/{observable/<world_id>/, ground_truth/<world_id>/, cache/worlds/<world_id>/}
  features/
    boundary.py, point_in_time.py, feature_sets.py, semantic.py
  models/
    base.py, b0_nearest.py, b1_weighted.py, m2_a.py, m2_b.py, m3_lightgbm.py, m4_debiased.py
  evaluation/
    oracle_metrics.py, funnel_metrics.py, exposure_metrics.py
    significance.py, harness.py
  experiments/{run_single.py, run_sweep.py, run_ablation.py, config_expand.py}
  demo/app.py
  runs/<run_id>/
  tests/ (§28)
  requirements.txt
```

# 4. Dependency direction and import boundaries

Direction: `config → simulator → data → features → models → evaluation → experiments → runs`, with exactly one sanctioned back-edge: `evaluation → simulator.replay`.

- `simulator/` — the only package that constructs or reads hidden state. Writes both stores.
- `features/` — reads `data/observable/` and `config/` only. **Never** imports `simulator.hidden_state`, `simulator.suitability`, `simulator.world_builder`, or anything under `data/ground_truth/`. Owns semantic-embedding generation (`features/semantic.py`) — semantic similarity is feature engineering, not modeling, and lives here, not under `models/`.
- `models/` — consumes only feature frames produced by `features/`. Never touches raw stores.
- `evaluation/` — the only other package permitted to read `data/ground_truth/` (oracle + exposure tracks only), and the only package besides `simulator/` permitted to call into `simulator` — and even then, only `simulator.replay.replay_funnel`, never `simulator.hidden_state`, `simulator.suitability`, or `simulator.world_builder` directly. `replay_funnel(ranking, hidden_state_bundle, rng)` takes an already-loaded, task-scoped bundle as a plain argument — it does not read from disk or expose a path to arbitrary simulator state; the caller (`evaluation/funnel_metrics.py`) is responsible for loading that narrow bundle using its own already-granted ground-truth read permission.
- `demo/` — imports `features/`, a frozen `models/` ranker, and `simulator.candidate_filter` (observable-only logic, so this doesn't violate the hidden-state boundary). The model itself never calls `candidate_filter`; the demo does, as orchestration, and hands the model only the resulting feature frame. This resolves the apparent tension between "models consume feature frames only" and "the demo may call candidate_filter" — they operate at different layers.

Enforcement: `tests/test_no_leakage_imports.py` statically scans `features/`, `models/`, and `demo/` for forbidden references (`ground_truth`, `hidden_state`, `suitability`, and — for everyone except `evaluation/` — any `simulator` import beyond shared config) and fails the build if found.

# 5. Canonical data model

All tables Parquet except `taxonomy.yaml`/`zones.yaml` (static YAML config) and `world_meta.json` (JSON).

**Worker** (`data/observable/<world_id>/workers.parquet`): `worker_id` (PK, join-key only, never a feature), `zone_id` (FK), `service_radius_km` (float), `declared_category` (FK→taxonomy.categories, not null), `declared_subskill_tags` (list[string], can include bridge-skill tags), `years_experience` (int ≥0), `declared_price` (float >0), `verification_flag` (bool), `bio_text` (string), `joined_at` (timestamp). No `is_active`/churn field — the approved generation design never specifies worker departure, so the only real availability gate is the `joined_at ≤ posted_at` point-in-time check in §9; inventing a placeholder boolean would be adding a field the design doesn't support.

**Customer** (`customers.parquet`): `customer_id` (PK, join-key only), `zone_id` (FK), `joined_at`.

**Task** (`tasks.parquet`): `task_id` (PK), `customer_id` (FK), `zone_id` (FK), `declared_category` (FK, **nullable** — deliberate ambiguity mechanism), `free_text` (string, always present), `urgency` (ordinal), `budget` (float >0, **nullable**), `posted_at` (timestamp — the point-in-time anchor for every feature computation). No `expires_at`/`fulfilled` column — fully derivable from `interactions`, not stored redundantly.

**Interaction** (`interactions.parquet`): one row per (task, worker) pair **actually shown** — never one row per full W(q). `interaction_id` (PK), `task_id` (FK), `worker_id` (FK), natural-key uniqueness on (task_id, worker_id), `rank_position` (int ≥1 — observable at training-time only, forbidden as any model feature at serving or training time; used exclusively, externally, to reconstruct M4's propensity weight), `funnel_depth` (int {0,1,2,3,4}: 0=impression,1=viewed,2=contacted,3=booked,4=completed), `booking_outcome` (enum {null, "completed", "not_completed"}, populated only when funnel_depth ≥3 — independent of `funnel_depth`, which never regresses once it reaches 3; this single field replaces any "cancellation" vs "no-show" distinction, since no mechanistically distinct hidden process for the two was ever specified — they are not reintroduced as separate mechanisms anywhere in this architecture), `rating` (int 1–5, null unless `booking_outcome`="completed"), `viewed_at/contacted_at/booked_at/completed_at` (nullable timestamps), `policy_id` (string, logging only, e.g. "baseline_v1").

**Hidden worker state** (`data/ground_truth/<world_id>/hidden_worker_state.parquet`): `worker_id` (PK, 1:1), `true_specialization_vector` (float[]), `true_competence` (float), `true_reliability` (float), `bio_quality_noise` (float).

**Hidden customer state** (`hidden_customer_state.parquet`): `customer_id` (PK), `customer_type` (enum {comparer, satisficer, urgency_driven}), `price_sensitivity`, `trust_sensitivity`, `comparison_thoroughness` (float each).

**Hidden task state** (`hidden_task_state.parquet`): `task_id` (PK), `true_task_type` (FK→taxonomy.task_types), `true_requirement_vector` (float[]), `true_difficulty` (float).

**Suitability/oracle table** (`suitability.parquet`): composite PK (`task_id`, `worker_id`), one row per pair in that task's **full** W(q) at generation time (not just shown workers, not the whole worker population). `S` (float), `specialization_match_term`, `competence_term`, `reliability_term`, `feasibility_term`, `price_fit_term`, `noise_term` (float each), `world_id` (string — renamed from the earlier draft's `generation_config_id`; this is the same identifier used as the world's cache-directory name and recorded in `world_meta.json`, not a second, differently-named identifier).

**Behavior-draw table** (`behavior_draws.parquet`): composite PK (`task_id`, `worker_id`, `stage` ∈ {examination, view, contact, booking_decision}) — one row only for stages a candidate actually reached under the cascade. `draw_probability` (float), `outcome` (bool), `customer_rule_fired` (string).

**World metadata** (`world_meta.json`): `world_seed`, `config_hash`, `generation_code_commit` (covering the entire `simulator/` package — see §25), `generation_timestamp`, generation-affecting dependency versions (numpy, pandas).

**Taxonomy** (`config/taxonomy.yaml`): `categories[]`, `sub_skills[]` (per category), `crosscutting_skills[]` (feed reliability, not specialization-match), `bridge_skills[]` (`skill_id`, `grants_categories: [category_id,...]`), `task_types[]` (`category_weights`, `difficulty_tag`, phrasing-bank refs).

**Zones** (`config/zones.yaml`): `zone_id, name, lat, long, density_tier`.

**Split assignment** (`data/observable/<world_id>/split.parquet`): `task_id, split_name {train,val,test,random_debug}, day_index` — generated once per world, read identically by every model (§20).

# 6. Observable vs hidden stores

Directory-level separation (`data/observable/` vs `data/ground_truth/`), enforced mechanically by the import-boundary test in §4 rather than by column convention. No hidden column ever lives inside `data/observable/`; no observable aggregate is ever baked as a static column that could go stale (reputation, completion rate, and conversion rate are always computed fresh, point-in-time, from `interactions` — never stored on `workers`). The one process-level (not code-structure) discipline this doesn't mechanically catch: repeatedly checking oracle-test performance to guide iterative tuning is itself a leakage path even though it never touches a feature column — closed procedurally in §22 via two distinctly-named harness entry points.

# 7. Configuration architecture

No configuration framework — plain YAML/JSON, read into plain dicts.

- `taxonomy.yaml`/`zones.yaml`: static, validated at load (every `grants_categories` and `category_weights` key references a real category; density tiers ∈ {high, medium, low}).
- `config/world/*.yaml`: `world_seed` (required, no default), volume knobs (`n_workers, n_customers, n_tasks, window_days`), the seven sensitivity parameters (each a named level from a small enum, not free-form floats), `exposure_top_n`, `detour_factor`, **`baseline_policy_epsilon`** (new field, required, validated > 0 — see §11).
- `config/model/*.yaml`: B1's seven hand-set weights (non-negative); M3/M4's LightGBM hyperparameters; M4's `propensity_clip_max`. Each carries its own `model_seed`, independent of `world_seed`.
- `config/experiment/*.yaml`: a flat reference to one world config, a list of model configs, a seed list, a split-strategy tag. No inheritance chains.

At run start, the full experiment+world+model configuration is resolved into one merged dict and snapshotted verbatim to `runs/<run_id>/config.json` — that snapshot, not the source YAML files, defines what "reproducing this run" means.

# 8. Simulator architecture

Generation order and RNG ownership (see §26 for the full RNG table):

load static config → hidden worker generation → observable worker emission → hidden customer generation → observable customer emission → time-ordered task generation → candidate filtering (W(q), §9, deterministic, no RNG) → full-pool suitability (§10) → baseline exposure (§11) → behavior cascade (§13) → completion/rating → persistence (writes both stores + `split.parquet` + `world_meta.json`).

Each generation stage owns its own `default_rng`, derived from a fixed named `spawn_key` off the root `world_seed` (§26) — never a shared sequential stream.

# 9. Candidate-pool W(q)

Worker w ∈ W(q) for task q, using observable data only, iff **all** of:

1. `w.joined_at ≤ q.posted_at` (point-in-time eligibility — closes the "retrospective availability" leakage risk structurally rather than as a discipline to remember).
2. Category eligibility: if `q.declared_category` is null, **every** worker passes (no observable signal exists to exclude anyone; this is the deliberate ambiguity mechanism, and downstream text-aware models are expected to do the real disambiguation work). Otherwise, `w.declared_category == q.declared_category` **or** `w.declared_subskill_tags` contains a bridge skill whose `grants_categories` (from `taxonomy.yaml`) includes `q.declared_category`. Bridge skills are declared through the same `declared_subskill_tags` list as domain skills — the only observable channel available for this, now made explicit rather than left implicit.
3. `haversine(w.zone.centroid, q.zone.centroid) × detour_factor ≤ w.service_radius_km` — the same distance definition reused as the `distance_ratio` feature's numerator, so there is exactly one notion of distance in the system.

W(q) is not persisted as its own table — it's cheap to recompute and persisting it would create a second source of truth that could drift from the schema it derives from. Oracle evaluation determines the candidate universe for a task by reading `suitability.parquet`'s row set for that `task_id` directly (that row set *is* W(q) at generation time by construction), rather than recomputing via `candidate_filter.py` — this sidesteps any risk of the harness's live recompute drifting from what generated the cached suitability table, though §25's cache-invalidation scope also guards this belt-and-suspenders.

No condition above references S, hidden task type, or any hidden worker trait.

# 10. Suitability/oracle S(w,q)

S = f(specialization_match(true_spec_vec, true_req_vec) × difficulty_scaling, competence_term, reliability_term, feasibility_term, price_fit_term) + noise_term — five named, decomposed components plus noise, matching the original two-layer simulator design (hidden layer → combination layer → observable emission layer). Computed exclusively inside `simulator/suitability.py`, called only from `world_builder.py`, for every pair in a task's full W(q) — never for ineligible workers, never for the whole worker population. Stored only in `suitability.parquet` (ground truth). Unreachable from `features/` and `models/` by the import-boundary test; reachable from `evaluation/` only as the *output table*, joined to model output by ID strictly after scores exist — `oracle_metrics.py` never imports `simulator.suitability`, the computing function, at all.

# 11. Baseline exposure policy

**The baseline exposure policy is an epsilon-mixture policy** — not Plackett-Luce (considered and rejected; see §34): per task, rank the full W(q) either deterministically by a fixed, non-configurable, observable-only heuristic score (category-match + distance — a strict subset of B1's inputs, deliberately weaker so the policy stays distinct from any evaluated model) with probability (1−ε), tie-broken by `worker_id` ascending; or by a uniformly random permutation of W(q) with probability ε. The resulting top-N (`exposure_top_n`) is shown and logged as Interaction rows, tagged with a versioned `policy_id` (e.g. "baseline_v1" — bumped if the heuristic formula or ε's role ever changes definition, so a cached world generated under a different policy definition is never conflated with a new one).

`baseline_policy_epsilon` (ε) is a world-config field, **validated as strictly > 0** — ε=0 is mathematically well-defined but must be rejected at config-validation time, since it reintroduces exactly the "permanent zero-exposure worker" failure the "never purely deterministic" principle exists to prevent (any worker whose deterministic heuristic rank exceeds N would otherwise have zero probability of ever being logged).

# 12. Exact propensity mechanism

Let `heuristic_rank(w,q)` be worker w's position under the deterministic branch — sort all of W(q) by `heuristic_score(w,q)` descending, ties broken by `worker_id` ascending (a fixed, deterministic tie-break is required so `heuristic_rank` is a genuine bijection into {1,...,|W(q)|}; the specific tie-break key is an implementation detail, but that some fixed key exists is locked).

For any rank r ∈ {1,...,|W(q)|}:

```
π(w, r | q) = (1 − ε) · 1[r = heuristic_rank(w, q)]  +  ε · (1 / |W(q)|)
```

defined over the **full** candidate pool ranking the policy generates internally, before top-N truncation. `P(worker appears in top-N) = Σ_{r=1}^{N} π(w,r|q)` is a distinct, marginal quantity — **M4 does not use it.** M4 uses only `π(w, r_observed|q)`, the single term for the exact logged rank. A worker who lands beyond rank N under either branch receives no interaction row at all and hence no M4 training row — not because their propensity is undefined (it isn't), but because they weren't exposed.

Reconstructing π for any logged row requires only observable task/worker data (to recompute every W(q) member's heuristic score and hence `heuristic_rank`), taxonomy/zones config, world configuration (ε), the fixed tie-break rule, and the versioned `policy_id` (pinning the heuristic-score formula, which is fixed by code/policy version, not a YAML knob). No hidden state is required.

Edge cases: |W(q)|=1 → π=1 regardless of ε, formula degenerates correctly with no special-casing. ε=1 → π is uniform (1/|W(q)|) for everyone — mathematically valid but degrades funnel-label realism for every model, not just M4; a poor calibration choice, not a rejected one. N ≥ |W(q)| → truncation is a no-op, everyone shown; N < |W(q)| → the typical case.

# 13. Behavior cascade and replay

`simulator/behavior_model.py` exposes a single pure, stateless function, `run_cascade(shown_list, hidden_state_bundle, rng) -> CascadeOutcome`, reused for both baseline-policy generation and evaluation replay — never two separate implementations. Cascade order: impression → examination (rank-decay × customer's `comparison_thoroughness`, itself scaled down by task `urgency` via an `effective_budget` mechanism — the resolved interaction between task-level urgency and customer-type-level thoroughness) → view → contact decision (function of S, price-fit vs. `price_sensitivity`, reputation pull vs. `trust_sensitivity`, bio-quality-influenced perceived trust) → booking (cascade stops at the first contacted candidate the customer books, or when the shown list/effective budget is exhausted — an unfulfilled task is fully representable, with each shown candidate retaining whatever depth it individually reached) → completion (driven mainly by `true_reliability`, secondarily by S mismatch, producing `booking_outcome`) → rating (only for `booking_outcome`="completed", positively skewed, centered on true competence).

`simulator/replay.py`'s `replay_funnel(ranking, hidden_state_bundle, rng)` calls this same `run_cascade()` at evaluation time with a candidate model's ranking substituted for the baseline policy's shown list. Its RNG is derived from a namespace that is **model-identity-independent**: `SeedSequence(world_seed, spawn_key=(1000, task_id))` — never incorporating which model produced the ranking being replayed — so replaying the same task under B0, B1, M2, and M3 all draw from an identical stream, making the funnel-replay comparison genuinely paired.

# 14. Feature architecture

One shared engine, `features/point_in_time.py`, computes every interaction-derived feature and its smoothing prior as a function of an explicit `as_of` timestamp (always the scored task's own `posted_at`), filtering `interactions` strictly to rows before it. `features/feature_sets.py` declares, per model stage, which named functions to call — this is the single place the point-in-time logic lives, so B1's and M3's shared features (e.g. `smoothed_reputation`) can never silently drift into two different implementations. `features/boundary.py` holds the feature whitelist every declared feature name is validated against at load time. `features/semantic.py` owns the frozen sentence-transformer: it embeds task free-text and worker (bio+tags) text separately and emits one scalar (`semantic_similarity`) into the shared feature frame — semantic embedding is feature engineering and lives here, never under `models/`.

# 15. Canonical feature contracts

| # | Feature | Source | Transformation | Missingness | Constant within task? | B0 | B1 | M2-A | M2-B | M3 | M4 |
|---|---|---|---|---|---|:-:|:-:|:-:|:-:|:-:|:-:|
| 1 | distance_ratio | workers.zone/service_radius, tasks.zone, zones.yaml | haversine × detour_factor / service_radius | none | No | ✓ | ✓ | | ✓ | ✓ | ✓ |
| 2 | category_match | workers.declared_category, tasks.declared_category, taxonomy.yaml | {0, 0.5, 1.0, NaN} | NaN when task category missing — native LightGBM handling for M3; folded to a structurally inert constant for B1 | No | | ✓ | | ✓ | ✓ | ✓ |
| 3 | lexical_overlap | workers.declared_subskill_tags, tasks.free_text | fraction overlap | none | No | | ✓ | | ✓ | ✓ | ✓ |
| 4 | years_experience | workers.years_experience | log1p | none (0 valid) | No | | ✓ | | ✓ | ✓ | ✓ |
| 5 | price_fit | workers.declared_price, tasks.budget | ratio; category-median fallback (train-split-fit) if budget missing | fallback substitution, never NaN | No | | ✓ | | ✓ | ✓ | ✓ |
| 6 | verification_flag | workers.verification_flag | raw | none | No | | ✓ | | ✓ | ✓ | ✓ |
| 7 | smoothed_reputation | interactions, as_of-filtered | shrinkage toward as_of-filtered global prior | well-defined at n=0 | No | | ✓ | | ✓ | ✓ | ✓ |
| 8 | urgency | tasks.urgency | ordinal int | none | **Yes** (task-level) | | | | | ✓ | ✓ |
| 9 | semantic_similarity | features/semantic.py | cosine similarity | none | No | | | ✓ | ✓ | ✓ | ✓ |
| 10 | category_specific_completion_count | interactions, as_of-filtered | log1p | 0 valid, no flag | No | | | | | ✓ | ✓ |
| 11 | category_specific_smoothed_rating | interactions, as_of-filtered | shrinkage toward as_of-filtered category prior | well-defined at n=0 | No | | | | | ✓ | ✓ |
| 12 | completion_rate | interactions, as_of-filtered | shrinkage toward as_of-filtered global prior | well-defined at n=0 | No | | | | | ✓ | ✓ |
| 13 | contact_booking_conversion | interactions, as_of-filtered | shrinkage toward as_of-filtered prior | well-defined at n=0 | No | | | | | ✓ (flagged for scrutiny) | ✓ (flagged) |
| 14 | budget_missing | tasks.budget | boolean (tasks.budget.isna()) | is the indicator itself | **Yes** (task-level) | | | | | ✓ | ✓ |

**Exact counts, by literal enumeration**: B0 = 1. B1 = 7 (rows 1–7). M2-A = 1 (row 9). M2-B = 8 (rows 1–7 + 9). **M3 = 14** (rows 1–14). M4 = 14, identical columns to M3.

`task_category_missing` is **not** a model feature anywhere: `category_match` already carries genuine `NaN` when the task's category is missing, and LightGBM's native missing-value handling already learns the optimal branch for that — a companion flag would be pure redundancy. `budget_missing`, by contrast, **is** an M3/M4 feature: `price_fit` never goes to NaN, since missing budget always triggers a category-median fallback substitution — without the explicit flag, the model would have no way to distinguish a real-budget-based `price_fit` from a fallback-substituted one. This asymmetry follows directly from the missingness-handling choices already made for each feature, not from a preference.

`urgency` and `budget_missing` are constant within any single task's candidate group but vary across the training population of tasks (§ constant-within-group principle, below). `rank_position` is never a feature for any model at any stage — its only use anywhere in the system is external to the feature frame, to reconstruct M4's propensity weight. IDs (`worker_id`, `customer_id`, `task_id`) and `policy_id` are join/logging fields only, never features, for any model.

**Constant-within-group principle**: a feature constant within one task's group but varying across tasks (`urgency`, `budget_missing`) is unusable by B1, whose single fixed linear formula is applied independently per task — adding the same constant to every candidate's score in a group cannot change relative order, a mathematical fact, not a modeling limitation. The same feature is usable by M3, which is fit jointly across many task-groups simultaneously — a split on `urgency` can learn cross-group interaction effects (e.g. "when urgency is high, weight distance more than price_fit") without ever needing within-group variation. The claim "urgency is constant within a task, therefore M3 cannot use it" is false, and this document exists partly to prevent that claim from being made during implementation. A feature that were constant *globally* (across every task and worker, not just within one group) would be genuinely useless at any level — no feature in this design falls into that category.

# 16. Model interfaces

```
class Ranker(Protocol):
    def fit(self, train_features: DataFrame, groups: Series, seed: int) -> None: ...
    def score(self, candidate_features: DataFrame) -> np.ndarray
```

(Illustration only, not implementation.) `fit` is a no-op for B0/B1/M2-A/M2-B (weights come from config, not learned); real for M3/M4. `groups` = task_id boundaries. `score` returns one value per row; the harness, not the model, sorts descending within a group. M4's `fit` takes one additional external argument, `sample_weight` — otherwise identical to M3's. Serialization: LightGBM's native `.txt` for M3/M4; non-learned models write only a `model_manifest.json` (`{model_type, config_file_hash, feature_set_version}`), no weights file.

# 17. B0/B1/M2/M3/M4 architecture

- **B0**: nearest-first sort (plus a random-among-eligible floor variant), by ascending `distance_ratio`. pandas only, zero parameters, noise/ambiguity-invariant by construction.
- **B1**: hand-crafted linear weighted score over its 7 features (§15), weights from `config/model/b1_weights.yaml`. Missing-budget fallback = category-median comparison. Missing-category → `category_match` folded to a structurally inert constant (no special-case code needed, since a constant term can't move a linear ranking).
- **M2-A**: pretrained sentence-transformer (MiniLM-scale, frozen inference only) cosine similarity, ranked by direct sort — no training. TF-IDF+cosine (scikit-learn) is a cheap secondary robustness comparison, not primary.
- **M2-B**: B1's formula + one new hand-set weight for `semantic_similarity` — still non-learned, same methodology as B1, isolating the marginal value of adding semantic signal without also changing the combination method.
- **M3**: LightGBM's native LambdaRank ranking objective, grouped by task_id, trained pairwise. Selected over XGBoost (no decisive advantage), CatBoost (categorical-handling strength doesn't apply here), and a manual sklearn pairwise transform (would push partial-exposure-grouping logic onto us). Training rows = exposed interactions only; unexposed W(q) candidates never appear as rows and are never synthesized as negatives; groups never cross task boundaries; ties are permitted and contribute no forced preference; a task where every exposed row shares one label contributes no signal (tracked as a sparsity diagnostic, not filtered out).
- **M4 (conditional)**: identical to M3's setup, with per-row `sample_weight = min(1/π, clip_max)` (§12) added to the training call — same API, no new dependency. Built only if M3's results show an oracle/funnel divergence large enough to justify it; otherwise "we measured this gap; correcting it is future work" is the legitimate stopping point.

Library stack (final): Python, NumPy, pandas, scikit-learn, scipy, LightGBM, sentence-transformers, matplotlib(+seaborn optional). `ndcg_score` (scikit-learn) and `kendalltau`/`wilcoxon`/`ttest_rel`/`bootstrap` (scipy) cover every evaluation/significance need — no dedicated recsys-evaluation library required.

# 18. Training-label definition

`funnel_depth` — 0=impression, 1=viewed, 2=contacted, 3=booked, 4=completed — is the M3/M4 training label, grouped by task. `booking_outcome` ({completed, not_completed}) is an **independent** field, populated only when `funnel_depth ≥ 3`; `funnel_depth` never regresses once it reaches 3 regardless of the eventual outcome. `rating` is a separate, continuous secondary signal for funnel *evaluation* only, never folded into the label. Wording discipline, preserved everywhere: funnel depth is an "observed relevance signal/proxy" for suitability, never a "measurement" of it — it remains contaminated by exposure, customer behavior, and selection effects, which is exactly why the independent oracle track exists.

# 19. Point-in-time and leakage rules

For a task q posted at t: `smoothed_reputation`, `category_specific_completion_count`, `category_specific_smoothed_rating`, `completion_rate`, `contact_booking_conversion` — and their underlying smoothing priors — use only `interactions` rows with `posted_at < t` belonging to the relevant worker/category, never any row from q itself, never anything at or after t.

Two genuinely different categories of "statistic learned from data," not to be conflated:

- **Split-fitted statistics** (derived from static fields that don't change over time within this design): the TF-IDF vocabulary/IDF weights and the category-median-price fallback. Fit once on the training split, applied unchanged to validation/test — no further temporal recomputation needed, since the underlying fields (`free_text`, `declared_price`) are static per task/worker.
- **Point-in-time statistics** (derived from time-varying `interactions`): the category-level smoothing priors underlying rows 7, 11, 12, 13 of §15. These must be `as_of`-filtered exactly like the per-worker aggregates they complement — a single global prior fit once over the whole training split would leak future interactions into an early training task's smoothing prior. These live inside `point_in_time.py` as `as_of`-parameterized functions, never as separately-fit global constants.

Forbidden as any feature source, for any model, at any stage: `suitability.parquet`, `hidden_worker_state`, `hidden_customer_state`, `hidden_task_state`, `behavior_draws`, any interaction timestamped at or after the scored task, the current task's own outcome, `rank_position`, raw exposure count, and `policy_id`/any ID.

# 20. Temporal split architecture

`split.parquet` — generated once per world immediately after task generation, from `posted_at` quantiles at 60/20/20, ties broken deterministically by `task_id` — is the single canonical split assignment; every model and evaluator reads this file rather than recomputing a temporal cutoff independently. `random_debug` is a distinctly-named alternate assignment for pipeline sanity-checks only, never used for reported results. Cold-start/history buckets (0/1–5/6–20/20+) and the optional unseen-task-type slice are filters over the persisted test split, not separate splits. The point-in-time rule (§19) is anchored to each task's own `posted_at`, independent of split boundaries — so it protects against both "test leaking into training" and "a later training-split task leaking into an earlier one," automatically, by the same mechanism.

# 21. Evaluation architecture

Three tracks. **Oracle**: NDCG@K (K~5–8, continuous S as gain), Kendall's tau, best-worker hit-rate@K — computed per task, averaged per (model, seed); MAP@K/Recall@K are optional robustness checks only. **Funnel**: fulfillment rate, booking rate (primary), completion/no-show rate, rating, full funnel-stage breakdown (secondary) — obtained via `simulator.replay`, not the historical baseline-policy log, since the funnel track measures what *this* model's ranking would produce; computed per task/per booked-subset, averaged per (model, seed). **Exposure/cold-start**: worker exposure share, Gini coefficient, exposure–S correlation, catalog coverage, performance-by-history-bucket, cold-start-bucket funnel/oracle outcomes — Gini and coverage computed pooled per seed from observable exposure counts alone; exposure–S correlation additionally requires `suitability.parquet`.

# 22. Oracle vs funnel evaluation discipline

`evaluation/harness.py` exposes two distinctly-named entry points: `evaluate_funnel_validation(...)`, safe to call repeatedly inside a tuning/sweep loop since it never touches ground truth; and `evaluate_oracle_test(...)`, intended to run exactly once per already-frozen model configuration. `experiments/run_sweep.py` and `run_ablation.py` only ever call the funnel-validation entry point in their internal comparison loops — the oracle-test entry point is invoked only from `run_single.py`, manually, after hyperparameters are locked. **Exposure–S correlation is test-only for the same reason as the oracle metrics** — it reads `suitability.parquet` — and must not be checked during iterative development the way Gini/coverage safely can be. This closes the indirect-leakage-via-model-selection risk that column-level access control alone cannot catch.

# 23. Statistical evaluation

Every (model, seed) run writes one row per metric to a flat seed-level results table (`model_id, world_seed, split, metric_name, value`). Paired comparisons always join on `world_seed`. Wilcoxon signed-rank is primary; paired t-test is a cross-check reported alongside, never instead. Bootstrap CI over seeds plus median/IQR are reported together. Seed count starts at ~10, increased only if CIs are too wide. Sensitivity-sweep significance claims are treated as descriptive/trend-level evidence given the necessarily small per-cell seed budget, not over-claimed per-cell significance.

# 24. Experiment architecture

`experiments/config_expand.py` expands one experiment config into concrete (world_config, model_config, seed) triples — one run per triple. A model comparison = one world config × several model configs × the seed list. An ablation (M3-no-text, M3-no-price) = a model-config variant run through the same expansion. An OFAT sensitivity sweep = one world config per swept parameter level (holding the other six at baseline) × the four core model configs × the seed list, plus three named interaction scenarios — bounded at ~20–25 configs, not factorial. M4 is not part of the default expansion; it's a separate, manually-invoked configuration, run only after reviewing M3's results.

# 25. Caching and reproducibility

Reproducibility is defined as **deterministic logical data equivalence**, not byte-identical Parquet files — Parquet library/version differences can change file bytes without changing logical content. The reproducibility test canonicalizes each table (sort by primary key, reset index, fix column order/dtypes) and compares via full equality or a row-wise hash of the canonicalized content.

`world_id = hash(world_seed, resolved_world_config_content, taxonomy_content_hash, zones_content_hash)` — the cache key must include the static reference files' content, not just the world-config YAML, otherwise a taxonomy or zones edit with an unchanged world-config file would silently reuse a stale cached world. Cache validity additionally requires `generation_code_commit` (in `world_meta.json`) to match the current commit, and that commit must cover the **entire** `simulator/` package, including `candidate_filter.py` — not just the generation-stage modules — so a candidate-eligibility logic change is guaranteed to invalidate any cached world whose `suitability.parquet` was built under the old W(q) definition.

Provenance is split into two categories: **world-generation provenance** (world_seed, world config content, taxonomy/zones content, full-`simulator/`-commit, numpy/pandas versions) — invalidates the world cache when it changes; and **model/evaluation provenance** (model_seed, model config content, lightgbm/sentence-transformers/scikit-learn versions, embedding checkpoint+revision) — recorded per run, never invalidates the world cache. A LightGBM or embedding-library version bump does not force world regeneration; a numpy/pandas bump does.

# 26. RNG/seed architecture

| Random process | Namespace | Depends on | Must remain invariant when |
|---|---|---|---|
| Worker hidden generation | `SeedSequence(world_seed, spawn_key=(1,))` | world_seed only | any later-stage param changes |
| Worker observable emission | `spawn_key=(2,)` | world_seed only | any other stage changes |
| Customer hidden generation | `spawn_key=(3,)` | world_seed only | worker/task params change |
| Customer observable emission | `spawn_key=(4,)` | world_seed only | worker/task params change |
| Task generation | `spawn_key=(5,)` | world_seed only | worker/customer counts change |
| Suitability noise | `spawn_key=(6,)` | world_seed only | exposure/behavior params change |
| Exposure-policy randomization | `spawn_key=(7,)` | world_seed, ε | which model is later evaluated (n/a at generation time) |
| Behavior generation (baseline) | `spawn_key=(8,)` | world_seed | replay calls (separate namespace) |
| Funnel replay | `SeedSequence(world_seed, spawn_key=(1000, task_id))` | world_seed, task_id **only** | which model produced the ranking being replayed |
| LightGBM training | model config's own seed | model_seed (separate mechanism entirely) | world_seed, or regenerating the same world |
| Embedding inference | none — deterministic | checkpoint + library version (pinned) | any RNG state elsewhere |

Named `spawn_key` integers, not positional `.spawn(N)` — adding a new generation stage later cannot shift stages 1–8's streams. Replay's namespace (1000+) is chosen far outside the generation range and never incorporates model identity. LightGBM's seed and the embedding checkpoint are mechanically incapable of coupling to world generation, being entirely separate libraries with separate RNG state.

# 27. Run/artifact structure

```
runs/<run_id>/
  config.json               # fully resolved snapshot
  world_ref.json             # {world_id, world_seed, config_hash}
  model_artifacts/            # LightGBM .txt (if applicable) + model_manifest.json (always)
  metrics/{oracle.json, funnel.json, exposure.json}
  seed_level_results.parquet  # feeds the statistical layer (§23)
  plots/*.png
  logs/run.log
  provenance.json             # dependency versions + code commit
```

Filesystem-based, no MLflow/W&B/database.

# 28. Testing architecture

What each test proves: **import-boundary leakage** — `features/`/`models/`/`demo/` never reference forbidden hidden-side symbols. **Observable/hidden separation** — a full feature-frame build never opens a file under `data/ground_truth/`. **Point-in-time aggregation** — a feature computed at `as_of=t` reflects only interactions before t. **Normalization-statistics leakage** — split-fitted statistics (category-median, TF-IDF) exclude test-split rows. **Candidate-pool leakage** — W(q) never includes a worker who joined after `posted_at`, and correctly includes bridge-eligible workers. **Reproducibility** — canonicalized-frame equality across two generations of the same seed+config+commit. **RNG-independence** — perturbing one stage's parameters leaves other stages' streams bit-identical. **Suitability sanity** — S's components respond monotonically to their intended inputs in isolated synthetic cases. **Funnel sanity** — no `booked`/`completed` outcome without prior `contact`; never more than one booking per task. **Pairwise/group-boundary correctness** — LightGBM training groups exactly match task_id partitions; no unexposed candidate ever appears as a row. **Cold-start feature** — a zero-history worker's `smoothed_reputation` equals the category prior exactly, not `NaN`, not a population average. **Cache invalidation** — a commit mismatch (including within `candidate_filter.py`) forces regeneration even with matching seed+config hash. **Evaluation/model separation** — `oracle_metrics.py`/`exposure_metrics.py` only read `data/ground_truth/` after scores exist; `funnel_metrics.py` imports nothing from `simulator` except `simulator.replay`.

# 29. End-to-end execution contract

World creation (cache-checked per §25) → validation (schema/invariant checks) → temporal split read from persisted `split.parquet` → **[only observable data + split.parquet cross into feature generation]** → feature generation (`as_of`-correct) → **[only feature frames cross into training — no IDs, no raw stores]** → model training (funnel-validation-only tuning) → model freeze → **[frozen model + test-split feature frames cross into scoring]** → scoring → **[scores + ground truth cross into oracle evaluation, joined by ID only after scores exist]** → oracle evaluation (once, final) → **[scores cross into simulator.replay as a ranking; hidden state stays inside simulator/]** → funnel replay (model-identity-blind RNG) → **[replay outcomes cross into funnel evaluation]** → funnel evaluation → **[test-split exposures + ground truth cross into exposure evaluation]** → exposure evaluation → seed aggregation (repeat across ~10 seeds) → statistical comparison → artifact writing.

# 30. Implementation milestones M0–M11

| Milestone | Scope | Acceptance criteria |
|---|---|---|
| M0 | Repo skeleton, config loader/validator, import-boundary + RNG-independence tests | Import-boundary test passes against stub packages; malformed config rejected with a clear error; ε=0 rejected by validation |
| M1 | Hidden+observable generation, world_meta, split.parquet | Reproducibility test passes (canonicalized equivalence); RNG-independence test passes |
| M2 | Candidate filter, ε-mixture exposure policy, behavior cascade, interaction log | Funnel sanity tests pass; candidate-pool leakage test passes; sparsity/ε knobs visibly shift funnel statistics |
| M3 | Feature pipeline (B0's 1 feature), B0 ranker, all three evaluators wired, harness | A full `runs/<run_id>/` for B0 alone with non-degenerate oracle/funnel/exposure metrics |
| M4 | Full B1 (7-feature) pipeline and ranker | B1 measurably beats B0 on oracle NDCG at baseline sensitivity settings |
| M5 | `features/semantic.py`, M2-A, M2-B | Standalone semantic-similarity-vs-S-specialization-term correlation check produces a reportable number |
| M6 | M3 (14-feature LightGBM LambdaRank) | Pairwise/group-boundary correctness test passes; tuning log shows only funnel-validation metric consulted |
| M7 | Full evaluation/statistics layer across B0–M3, one seed | Oracle-vs-funnel divergence report produces non-trivial output for at least one model |
| M8 | Multi-seed (~10) runs across B0–M3 | Seed-level results table populated; bootstrap CI width reported |
| M9 | Ablations + OFAT sweep + 3 interaction scenarios | Both ablations produce a reportable oracle/funnel split; sweep stays within the ~20–25-config bound |
| M10 | M4 (conditional) | Entered only if M7/M9 show a position-bias-linked divergence large enough to justify it |
| M11 | Demo UI | Thin, read-only; calls only `features/` + a frozen `models/` ranker + `simulator.candidate_filter`; built last |

# 31. Locked architecture decisions

Package boundaries and their static enforcement; the complete canonical schema (§5); the observable/hidden physical separation and its enforcement mechanism; W(q)'s three eligibility conditions; S's computation scope (full W(q), simulator-only, never a feature source); the epsilon-mixture exposure policy's form; the exact-logged-rank propensity formula and clipped-IPW weight form; `ε > 0` as a validation rule; `funnel_depth`/`booking_outcome` as independent fields; `run_cascade()` as one pure function shared by generation and replay; replay's model-identity-independent RNG namespace; the point-in-time rule and its split-fitted-vs-point-in-time-statistic distinction; `split.parquet` as the single canonical split assignment; the exact feature contracts (B0=1, B1=7, M2-A=1, M2-B=8, M3=14, M4=14) and every inclusion/exclusion decision behind them; the Ranker interface shape; the oracle-test/funnel-validation separation in the harness, extended to exposure–S correlation; the world/model provenance split and cache-key/commit scope; the RNG namespace scheme; the milestone sequence and acceptance criteria.

# 32. Calibration decisions (NOT frozen — deliberately left open for M1/M2 implementation)

Exactly two areas, per the final resolution pass, and neither should be treated as already decided:

1. **The literal S(w,q) component formulas and weights** — how `specialization_match` scales with `difficulty`, the precise shape of `feasibility_term`, the relative weighting of the five components, and the noise distribution's parameters.
2. **The literal behavior-model probability functions and their numeric calibration values** — including the actual value of ε, the examination-decay curve's steepness, the category-level smoothing constants, LightGBM's hyperparameters, and `propensity_clip_max`.

These are structural placeholders by design — nothing in this document depends on their specific values, and choosing them belongs to M1/M2 implementation, informed by what produces realistic-looking generated data, not to this architecture pass.

# 33. Implementation details (developer's call, no review needed)

Embedding checkpoint choice within the MiniLM-scale sentence-transformers family; the specific tie-break key for `heuristic_rank` (worker_id ascending, chosen arbitrarily but fixed); file-reading/dataframe mechanics; internal function decomposition inside `point_in_time.py`; logging verbosity; test file organization.

# 34. Explicitly rejected approaches / anti-overengineering boundaries

**Plackett-Luce** was considered for the baseline exposure policy and rejected: while its full-ordering probability has a simple closed form, the *marginal* probability of one specific candidate landing at one specific rank — exactly what M4's exact propensity requires — is a genuine combinatorial computation requiring marginalization over every arrangement of the other candidates, directly contradicting the "no complicated counterfactual-learning framework" constraint already placed on M4. The epsilon-mixture policy replaces it, with a two-term closed-form propensity.

**`task_category_missing` as a model feature** was considered and rejected: it is fully redundant with `category_match`'s own native-NaN representation, which LightGBM already handles without help.

**`urgency` as a B1 feature** was considered (present in an early feature-engineering draft) and rejected: it is constant within every task's candidate group, and a linear-additive per-task score cannot have its ranking changed by a constant term. It remains valid for M3, which learns across groups, not within one.

**Byte-identical Parquet files** as the reproducibility criterion was rejected in favor of canonicalized logical-equivalence checking, since library/version differences can change file bytes without changing content.

**A mechanistic distinction between "cancellation" and "no-show"** was considered and rejected: no two mechanistically distinct hidden failure processes were ever specified for these, so they collapse into one `booking_outcome` value (`not_completed`) rather than inventing a distinction the design doesn't support.

**Placing semantic-embedding logic under `models/`** was considered (an early draft did this) and rejected: embedding text is feature engineering, and it now lives in `features/semantic.py`.

**Giving `evaluation/` unrestricted access to simulator internals** was considered (an early draft had it call `simulator.behavior_model` directly) and rejected in favor of the single narrow entry point `simulator.replay.replay_funnel`.

**Also explicitly out of scope, throughout**: any database (flat Parquet/CSV suffice at this scale); any GIS library or real road-network routing (haversine between hand-picked zone centroids only); MLflow/W&B or any experiment-tracking platform (filesystem-based runs suffice); SHAP/LIME (LightGBM's native feature importance answers the actual question — popularity-risk-feature reliance — directly); distributed training; production serving/latency/SLAs; a deep neural recommender architecture (the only neural component anywhere is a frozen, inference-only pretrained embedding); Kubernetes/Docker orchestration; real payments/escrow/production auth.

---

## Final internal consistency check (performed before freezing)

| # | Check | Status |
|---|---|---|
| 1 | Every schema field referenced identically everywhere | ✓ |
| 2 | Every model's feature count matches its literal list | ✓ |
| 3 | B1 = 7 | ✓ |
| 4 | M2-B = 8 | ✓ |
| 5 | M3 = 14 | ✓ |
| 6 | M4 = 14 | ✓ |
| 7 | task_category_missing not a feature | ✓ |
| 8 | budget_missing is an M3/M4 feature | ✓ |
| 9 | urgency is M3/M4-only, not B1 | ✓ |
| 10 | rank_position never a feature | ✓ |
| 11 | propensity is exact-logged-rank, not top-N inclusion | ✓ |
| 12 | epsilon-mixture, not Plackett-Luce | ✓ |
| 13 | evaluation reaches simulator only via simulator.replay | ✓ |
| 14 | feature generation never reads ground truth | ✓ |
| 15 | point-in-time priors are themselves point-in-time filtered | ✓ |
| 16 | static split-fitted stats not conflated with point-in-time stats | ✓ |
| 17 | split.parquet is the single canonical split assignment | ✓ |
| 18 | world cache identity includes taxonomy and zones content | ✓ |
| 19 | cache invalidation covers the full simulator package | ✓ |
| 20 | replay RNG never incorporates model identity | ✓ |
| 21 | booking_outcome independent of funnel_depth | ✓ |
| 22 | cancellation/no-show not reintroduced as separate mechanisms | ✓ |
| 23 | S never exposed to models | ✓ |
| 24 | unexposed candidates never synthesized as negatives | ✓ |
| 25 | oracle-test metrics cannot enter tuning | ✓ |

No inconsistencies found requiring correction.
