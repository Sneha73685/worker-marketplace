"""
Tests for evaluation/exposure_metrics.py's EXPOSURE METRICS + PROPENSITY
DIAGNOSTICS layer: ExposureCounts, ExposureRates, PropensityQuantiles,
PropensityDiagnostics, TaskExposureMetrics, ExposureMetrics,
compute_task_exposure_metrics, compute_exposure_metrics.

Core thesis under test: model ranking != actual exposure, and propensity is
CONSUMED (never recomputed from epsilon/pool size, never re-derived via
simulator.exposure_policy). Rates with a zero denominator are NaN, never a
misleading 0.0. Aggregate rates/propensity diagnostics are pooled
numerator/denominator across tasks, never an unweighted mean of per-task
values -- except the three explicitly-named macro-averages
(mean_candidates_per_task, mean_exposure_count_per_task,
mean_exposure_fraction_per_task), which ARE means by design.

Per the existing test-suite convention (tests/test_evaluation_input.py,
tests/test_funnel_metrics.py), fixtures are small, local, and
self-contained. Two fixture styles are used deliberately: `_task_record`,
which builds a `TaskEvaluationRecord` through the real
`evaluation.harness.build_task_evaluation_record` pipeline (realistic, and
exercises the harness regression-style); and direct
`CandidateEvaluationRow`/`TaskEvaluationRecord` construction, used only for
the malformed-input cases this module's own local validation exists to
catch -- states the harness pipeline cannot produce in the first place
(e.g. an exposed candidate with no propensity), so they must be hand-built
to bypass it.
"""

import ast
import math
from pathlib import Path

import pytest

from evaluation.exposure_metrics import (
    DEFAULT_INVERSE_PROPENSITY_CEILING,
    DEFAULT_PROPENSITY_FLOOR,
    ExposureCounts,
    ExposureMetrics,
    ExposureRates,
    PropensityDiagnostics,
    PropensityQuantiles,
    TaskExposureMetrics,
    compute_exposure_metrics,
    compute_task_exposure_metrics,
)
from evaluation.harness import (
    ActualExposure,
    CandidateEvaluationRow,
    EvaluationInput,
    TaskEvaluationRecord,
    build_task_evaluation_record,
    rank_candidates,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPOSURE_METRICS_SOURCE = REPO_ROOT / "evaluation" / "exposure_metrics.py"

_FORBIDDEN_MODULES = {
    "simulator", "simulator.hidden_state", "simulator.suitability", "simulator.world_builder",
    "simulator.behavior_model", "simulator.replay", "simulator.candidate_filter",
    "simulator.exposure_policy", "simulator.worker_gen", "simulator.customer_gen",
    "simulator.task_gen", "simulator.persistence", "simulator.config_loader",
    "experiments", "models",
}


def _imported_modules(py_file: Path) -> set:
    tree = ast.parse(py_file.read_text(), filename=str(py_file))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                modules.add(node.module)
    return modules


# ---------------------------------------------------------------------------
# Local, self-contained fixtures (mirrors tests/test_evaluation_input.py,
# tests/test_funnel_metrics.py)
# ---------------------------------------------------------------------------

import pandas as pd  # noqa: E402 -- only used by these test fixtures, never by the module under test


def _ranking(task_id: str, scores: dict, top_n: int):
    frame = pd.DataFrame({
        "task_id": [task_id] * len(scores),
        "worker_id": list(scores.keys()),
        "score": list(scores.values()),
    })
    return rank_candidates(frame, top_n=top_n).task_rankings[0]


def _exposure(task_id: str, exposed_worker_ids: list, *, policy_id="baseline_v1", propensities=None) -> ActualExposure:
    n = len(exposed_worker_ids)
    if propensities is None:
        propensities = [round(1.0 / (i + 2), 4) for i in range(n)]
    records = pd.DataFrame({
        "task_id": [task_id] * n,
        "worker_id": exposed_worker_ids,
        "rank_position": list(range(1, n + 1)),
        "propensity": propensities,
        "policy_id": [policy_id] * n,
    })
    return ActualExposure(
        task_id=task_id, policy_id=policy_id,
        exposed_ranking=tuple(exposed_worker_ids), exposure_records=records,
    )


def _task_record(task_id: str, scores: dict, exposed_worker_ids: list, *, top_n=None,
                  policy_id="baseline_v1", propensities=None) -> TaskEvaluationRecord:
    top_n = top_n if top_n is not None else max(len(scores), 1)
    ranking = _ranking(task_id, scores, top_n)
    exposure = _exposure(task_id, exposed_worker_ids, policy_id=policy_id, propensities=propensities)
    return build_task_evaluation_record(ranking, exposure, [])


def _row(worker_id: str, *, model_score=1.0, model_rank=1, model_shown=True,
         exposed=True, exposure_rank=1, propensity=0.5) -> CandidateEvaluationRow:
    return CandidateEvaluationRow(
        worker_id=worker_id, model_score=model_score, model_rank=model_rank,
        model_shown=model_shown, exposed=exposed, exposure_rank=exposure_rank,
        propensity=propensity, interaction=None,
    )


def _record(task_id: str, candidates: tuple, *, policy_id="baseline_v1") -> TaskEvaluationRecord:
    return TaskEvaluationRecord(task_id=task_id, policy_id=policy_id, candidates=candidates)


def _task_rate(metrics: ExposureMetrics, task_id: str, attr: str):
    (task,) = [t for t in metrics.task_metrics if t.task_id == task_id]
    return getattr(task.rates, attr)


# ===========================================================================
# Architectural boundary (Part 10)
# ===========================================================================

def test_exposure_metrics_imports_no_forbidden_modules():
    imported = _imported_modules(EXPOSURE_METRICS_SOURCE)
    hit = imported & _FORBIDDEN_MODULES
    assert not hit, f"evaluation/exposure_metrics.py imports forbidden module(s): {hit}"


def test_exposure_metrics_never_calls_propensity_recomputation_functions():
    """Matches tests/test_evaluation_input.py's own
    test_source_never_recomputes_propensity_formula convention: inspect the
    actual function bodies (never the module docstring, which legitimately
    NAMES these functions to explain why they are never called)."""
    import inspect

    from evaluation import exposure_metrics

    for func in (
        exposure_metrics.compute_task_exposure_metrics,
        exposure_metrics.compute_exposure_metrics,
        exposure_metrics._propensity_diagnostics,
        exposure_metrics._validate_exposure_row,
    ):
        source = inspect.getsource(func)
        assert "compute_rank_propensity" not in source
        assert "apply_exposure_policy" not in source
        assert "generate_exposure" not in source
        assert "1 - epsilon" not in source
        assert "1-epsilon" not in source


# ===========================================================================
# Empty cases (#1, #2)
# ===========================================================================

def test_empty_evaluation_input_is_valid_and_all_zero_or_nan():
    metrics = compute_exposure_metrics(EvaluationInput(task_records=()))
    assert metrics.task_count == 0
    assert metrics.task_metrics == ()
    assert metrics.counts == ExposureCounts(0, 0, 0, 0, 0, 0, 0, 0, 0.0)
    assert math.isnan(metrics.rates.exposure_rate)
    assert math.isnan(metrics.mean_candidates_per_task)
    assert math.isnan(metrics.mean_exposure_count_per_task)
    assert math.isnan(metrics.mean_exposure_fraction_per_task)
    assert metrics.propensity.exposed_propensity_count == 0
    assert math.isnan(metrics.propensity.effective_sample_size)


def test_one_task_zero_candidates_is_valid():
    record = _record("task_empty", ())
    m = compute_task_exposure_metrics(record)
    assert m.task_id == "task_empty"
    assert m.counts.candidate_count == 0
    assert math.isnan(m.rates.exposure_rate)
    assert m.propensity.exposed_propensity_count == 0


# ===========================================================================
# Population / exposure basics (#3, #4)
# ===========================================================================

def test_candidates_with_zero_exposure():
    record = _task_record("task_1", {"A": 2.0, "B": 1.0}, exposed_worker_ids=[])
    m = compute_task_exposure_metrics(record)
    assert m.counts.candidate_count == 2
    assert m.counts.exposed_count == 0
    assert m.counts.unexposed_count == 2
    assert m.rates.exposure_rate == 0.0  # defined: 0/2
    assert m.propensity.exposed_propensity_count == 0


def test_all_candidates_exposed():
    record = _task_record("task_2", {"A": 2.0, "B": 1.0}, exposed_worker_ids=["A", "B"], top_n=2)
    m = compute_task_exposure_metrics(record)
    assert m.counts.exposed_count == 2
    assert m.counts.unexposed_count == 0
    assert m.rates.exposure_rate == 1.0
    assert m.propensity.exposed_propensity_count == 2


# ===========================================================================
# Model-vs-exposure divergence (#5-#8)
# ===========================================================================

def test_exposure_entirely_within_model_top_n():
    record = _task_record("task_3", {"A": 3.0, "B": 2.0, "C": 1.0}, exposed_worker_ids=["A", "B"], top_n=2)
    m = compute_task_exposure_metrics(record)
    assert m.counts.model_shown_and_exposed_count == 2
    assert m.counts.model_shown_but_unexposed_count == 0
    assert m.counts.exposed_but_not_model_shown_count == 0


def test_exposure_extending_outside_model_top_n():
    """model top_n=1 shows only A; actual exposure shows A and C -- C is
    exposed but not model-shown, exercising the epsilon-mixture policy's
    ability to expose outside the model's top-N (it operates on full W(q))."""
    record = _task_record("task_4", {"A": 3.0, "B": 2.0, "C": 1.0}, exposed_worker_ids=["A", "C"], top_n=1)
    m = compute_task_exposure_metrics(record)
    assert m.counts.model_shown_count == 1  # A
    assert m.counts.model_shown_and_exposed_count == 1  # A
    assert m.counts.exposed_but_not_model_shown_count == 1  # C
    assert m.counts.model_shown_but_unexposed_count == 0


def test_model_top_n_candidate_not_exposed():
    record = _task_record("task_5", {"A": 3.0, "B": 2.0, "C": 1.0}, exposed_worker_ids=["C"], top_n=2)
    m = compute_task_exposure_metrics(record)
    # A, B are model_shown (top_n=2); only C is exposed.
    assert m.counts.model_shown_count == 2
    assert m.counts.model_shown_and_exposed_count == 0
    assert m.counts.model_shown_but_unexposed_count == 2
    assert m.counts.exposed_but_not_model_shown_count == 1


def test_exposed_non_model_shown_candidate_counted_correctly():
    record = _task_record("task_6", {"A": 2.0, "B": 1.0}, exposed_worker_ids=["B"], top_n=1)
    m = compute_task_exposure_metrics(record)
    rows = {c.worker_id: c for c in record.candidates}
    assert rows["B"].model_shown is False and rows["B"].exposed is True
    assert m.counts.exposed_but_not_model_shown_count == 1


# ===========================================================================
# Multiple tasks / unequal candidate counts (#9)
# ===========================================================================

def test_multiple_tasks_unequal_candidate_counts():
    record_1 = _task_record("task_7", {"A": 2.0, "B": 1.0}, exposed_worker_ids=["A"], top_n=2)
    record_2 = _task_record("task_8", {"X": 3.0, "Y": 2.0, "Z": 1.0}, exposed_worker_ids=["X", "Y"], top_n=3)
    metrics = compute_exposure_metrics(EvaluationInput(task_records=(record_1, record_2)))

    assert metrics.task_count == 2
    assert metrics.counts.candidate_count == 5  # 2 + 3
    assert metrics.counts.exposed_count == 3  # 1 + 2
    assert metrics.mean_candidates_per_task == pytest.approx(2.5)
    assert metrics.mean_exposure_count_per_task == pytest.approx(1.5)


# ===========================================================================
# Zero-denominator model-shown / non-model-shown populations (#10, #11)
# ===========================================================================

def test_zero_denominator_model_shown_population():
    """No candidate is model_shown (top_n effectively excludes everyone via
    a task with a shown_ranking that ends up empty is not directly
    constructible through rank_candidates with top_n>=1, so build directly:
    every candidate model_shown=False)."""
    record = _record("task_x", (
        _row("A", model_shown=False, exposed=True, exposure_rank=1, propensity=0.5),
        _row("B", model_rank=2, model_shown=False, exposed=False, exposure_rank=None, propensity=None),
    ))
    m = compute_task_exposure_metrics(record)
    assert m.counts.model_shown_count == 0
    assert math.isnan(m.rates.model_shown_exposure_rate)  # 0/0
    assert m.counts.not_model_shown_count == 2
    assert m.rates.non_model_shown_exposure_rate == pytest.approx(0.5)  # 1/2, defined


def test_zero_denominator_non_model_shown_population():
    """Every candidate is model_shown -> not_model_shown_count == 0."""
    record = _record("task_x", (
        _row("A", model_shown=True, exposed=True, exposure_rank=1, propensity=0.5),
        _row("B", model_rank=2, model_shown=True, exposed=False, exposure_rank=None, propensity=None),
    ))
    m = compute_task_exposure_metrics(record)
    assert m.counts.not_model_shown_count == 0
    assert math.isnan(m.rates.non_model_shown_exposure_rate)  # 0/0
    assert m.rates.model_shown_exposure_rate == pytest.approx(0.5)  # 1/2, defined


# ===========================================================================
# Propensity population (#12-#16)
# ===========================================================================

def test_empty_propensity_population():
    record = _task_record("task_9", {"A": 1.0}, exposed_worker_ids=[])
    m = compute_task_exposure_metrics(record)
    p = m.propensity
    assert p.exposed_propensity_count == 0
    for field in (p.propensity_min, p.propensity_max, p.propensity_mean, p.propensity_std,
                  p.inverse_propensity_min, p.inverse_propensity_max, p.inverse_propensity_mean,
                  p.effective_sample_size, p.fraction_low_propensity, p.fraction_high_inverse_propensity):
        assert isinstance(field, float) and math.isnan(field)
    assert p.propensity_quantiles == PropensityQuantiles(*([math.nan] * 7))


def test_single_valid_propensity():
    record = _task_record("task_10", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.25])
    m = compute_task_exposure_metrics(record)
    p = m.propensity
    assert p.exposed_propensity_count == 1
    assert p.propensity_min == p.propensity_max == p.propensity_mean == pytest.approx(0.25)
    assert p.propensity_std == pytest.approx(0.0)
    assert p.inverse_propensity_min == p.inverse_propensity_max == pytest.approx(4.0)
    assert p.effective_sample_size == pytest.approx(1.0)  # a single sample has ESS exactly 1


def test_multiple_propensities():
    record = _task_record("task_11", {"A": 3.0, "B": 2.0, "C": 1.0}, exposed_worker_ids=["A", "B", "C"],
                           top_n=3, propensities=[0.2, 0.5, 0.3])
    m = compute_task_exposure_metrics(record)
    p = m.propensity
    assert p.exposed_propensity_count == 3
    assert p.propensity_min == pytest.approx(0.2)
    assert p.propensity_max == pytest.approx(0.5)
    assert p.propensity_mean == pytest.approx((0.2 + 0.5 + 0.3) / 3)


def test_uniform_propensities():
    record = _task_record("task_12", {"A": 2.0, "B": 1.0}, exposed_worker_ids=["A", "B"],
                           top_n=2, propensities=[0.4, 0.4])
    m = compute_task_exposure_metrics(record)
    p = m.propensity
    assert p.propensity_std == pytest.approx(0.0)
    assert p.propensity_min == p.propensity_max == pytest.approx(0.4)


def test_very_small_propensity_is_valid_and_counted_as_low():
    record = _task_record("task_13", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[1e-6])
    m = compute_task_exposure_metrics(record, propensity_floor=0.01)
    p = m.propensity
    assert p.exposed_propensity_count == 1
    assert p.propensity_min == pytest.approx(1e-6)
    assert p.low_propensity_count == 1
    assert p.fraction_low_propensity == pytest.approx(1.0)
    assert p.invalid_propensity_count == 0  # small but strictly valid, never "invalid"


# ===========================================================================
# Invalid propensity values (#17-#20) -- fail loudly, hand-built to bypass
# the harness pipeline (which cannot produce these states).
# ===========================================================================

def test_invalid_zero_propensity_fails():
    record = _record("task_x", (_row("A", propensity=0.0),))
    with pytest.raises(ValueError, match="outside the valid range"):
        compute_task_exposure_metrics(record)


def test_invalid_negative_propensity_fails():
    record = _record("task_x", (_row("A", propensity=-0.1),))
    with pytest.raises(ValueError, match="outside the valid range"):
        compute_task_exposure_metrics(record)


def test_invalid_nan_propensity_fails():
    record = _record("task_x", (_row("A", propensity=float("nan")),))
    with pytest.raises(ValueError, match="non-finite propensity"):
        compute_task_exposure_metrics(record)


def test_invalid_propensity_greater_than_one_fails():
    record = _record("task_x", (_row("A", propensity=1.5),))
    with pytest.raises(ValueError, match="outside the valid range"):
        compute_task_exposure_metrics(record)


# ===========================================================================
# Invalid ranks / missing metadata (#21-#25)
# ===========================================================================

def test_invalid_exposure_rank_fails():
    record = _record("task_x", (_row("A", exposure_rank=0),))
    with pytest.raises(ValueError, match="malformed exposure_rank"):
        compute_task_exposure_metrics(record)


def test_duplicate_exposure_rank_fails():
    record = _record("task_x", (
        _row("A", exposure_rank=1),
        _row("B", model_rank=2, exposure_rank=1),
    ))
    with pytest.raises(ValueError, match="duplicate exposure_rank"):
        compute_task_exposure_metrics(record)


def test_missing_propensity_for_exposed_candidate_fails():
    record = _record("task_x", (_row("A", propensity=None),))
    with pytest.raises(ValueError, match="missing propensity"):
        compute_task_exposure_metrics(record)


def test_missing_exposure_rank_for_exposed_candidate_fails():
    record = _record("task_x", (_row("A", exposure_rank=None),))
    with pytest.raises(ValueError, match="missing exposure_rank"):
        compute_task_exposure_metrics(record)


def test_unexposed_candidate_with_accidental_propensity_fails():
    record = _record("task_x", (
        _row("A", exposed=False, exposure_rank=None, propensity=0.5),
    ))
    with pytest.raises(ValueError, match="fabricated"):
        compute_task_exposure_metrics(record)


def test_unexposed_candidate_with_accidental_exposure_rank_fails():
    record = _record("task_x", (
        _row("A", exposed=False, exposure_rank=1, propensity=None),
    ))
    with pytest.raises(ValueError, match="fabricated"):
        compute_task_exposure_metrics(record)


def test_duplicate_candidate_identity_fails():
    record = _record("task_x", (_row("A"), _row("A")))
    with pytest.raises(ValueError, match="duplicate"):
        compute_task_exposure_metrics(record)


def test_duplicate_model_rank_fails():
    record = _record("task_x", (
        _row("A", model_rank=1),
        _row("B", model_rank=1, exposed=False, exposure_rank=None, propensity=None),
    ))
    with pytest.raises(ValueError, match="duplicate model_rank"):
        compute_task_exposure_metrics(record)


# ===========================================================================
# Rank displacement (#26)
# ===========================================================================

def test_rank_displacement_calculation():
    """A: model_rank=1, exposure_rank=1 -> displacement 0.
    B: model_rank=2, exposure_rank=1 (exposed first despite lower model
    rank) -> displacement 1."""
    record = _record("task_x", (
        _row("A", model_rank=1, exposure_rank=2, propensity=0.5),
        _row("B", model_rank=2, exposure_rank=1, propensity=0.5),
    ))
    m = compute_task_exposure_metrics(record)
    assert m.counts.rank_displacement_sum == pytest.approx(1.0 + 1.0)
    assert m.rates.mean_rank_displacement == pytest.approx(1.0)


def test_rank_displacement_only_counts_exposed_candidates():
    record = _record("task_x", (
        _row("A", model_rank=1, exposure_rank=1, propensity=0.5),
        _row("B", model_rank=2, exposed=False, exposure_rank=None, propensity=None),
    ))
    m = compute_task_exposure_metrics(record)
    assert m.counts.rank_displacement_sum == pytest.approx(0.0)
    assert m.rates.mean_rank_displacement == pytest.approx(0.0)  # 0/1, over exposed_count=1 only


# ===========================================================================
# Pooled aggregate vs mean-of-task-rates (#27)
# ===========================================================================

def test_aggregate_exposure_rate_is_pooled_not_mean_of_task_rates():
    """task A: 1 exposed / 2 candidates = 0.5. task B: 1 exposed / 1
    candidate = 1.0. Unweighted mean would be 0.75; pooled is 2/3."""
    record_a = _task_record("task_14", {"P": 2.0, "Q": 1.0}, exposed_worker_ids=["P"], top_n=2)
    record_b = _task_record("task_15", {"R": 1.0}, exposed_worker_ids=["R"], top_n=1)
    metrics = compute_exposure_metrics(EvaluationInput(task_records=(record_a, record_b)))

    assert _task_rate(metrics, "task_14", "exposure_rate") == pytest.approx(0.5)
    assert _task_rate(metrics, "task_15", "exposure_rate") == pytest.approx(1.0)

    unweighted_mean = (0.5 + 1.0) / 2
    assert metrics.rates.exposure_rate == pytest.approx(2.0 / 3.0)
    assert metrics.rates.exposure_rate != pytest.approx(unweighted_mean)
    # ...but mean_exposure_fraction_per_task IS the unweighted mean, by design
    assert metrics.mean_exposure_fraction_per_task == pytest.approx(unweighted_mean)


def test_mean_exposure_fraction_per_task_skips_undefined_task_rates():
    record_a = _task_record("task_16", {"P": 1.0}, exposed_worker_ids=["P"], top_n=1)  # rate = 1.0
    record_b = _record("task_17", ())  # zero candidates -> undefined rate, must be skipped
    metrics = compute_exposure_metrics(EvaluationInput(task_records=(record_a, record_b)))
    assert metrics.mean_exposure_fraction_per_task == pytest.approx(1.0)


def test_aggregate_propensity_diagnostics_are_pooled_across_tasks():
    record_a = _task_record("task_18", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5])
    record_b = _task_record("task_19", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.25])
    metrics = compute_exposure_metrics(EvaluationInput(task_records=(record_a, record_b)))
    assert metrics.propensity.exposed_propensity_count == 2
    assert metrics.propensity.propensity_mean == pytest.approx((0.5 + 0.25) / 2)


# ===========================================================================
# ESS (#28) -- exact known case
# ===========================================================================

def test_ess_known_case_weights_1_2_3():
    """weights = 1/propensity = [1, 2, 3] -> propensities = [1, 0.5, 1/3].
    ESS = (1+2+3)^2 / (1^2+2^2+3^2) = 36/14."""
    record = _task_record(
        "task_20", {"A": 3.0, "B": 2.0, "C": 1.0}, exposed_worker_ids=["A", "B", "C"],
        top_n=3, propensities=[1.0, 0.5, 1.0 / 3.0],
    )
    m = compute_task_exposure_metrics(record)
    assert m.propensity.effective_sample_size == pytest.approx(36.0 / 14.0)


def test_ess_uniform_weights_equals_sample_count():
    """Equal propensities -> equal weights -> ESS == n exactly."""
    record = _task_record(
        "task_21", {"A": 2.0, "B": 1.0}, exposed_worker_ids=["A", "B"], top_n=2, propensities=[0.5, 0.5],
    )
    m = compute_task_exposure_metrics(record)
    assert m.propensity.effective_sample_size == pytest.approx(2.0)


# ===========================================================================
# Low-propensity / high-inverse-propensity thresholds (#29, #30)
# ===========================================================================

def test_low_propensity_threshold_configurable():
    record = _task_record(
        "task_22", {"A": 3.0, "B": 2.0, "C": 1.0}, exposed_worker_ids=["A", "B", "C"],
        top_n=3, propensities=[0.005, 0.05, 0.5],
    )
    default = compute_task_exposure_metrics(record)  # default floor 0.01
    assert default.propensity.low_propensity_count == 1  # only 0.005
    assert default.propensity.fraction_low_propensity == pytest.approx(1.0 / 3.0)

    stricter = compute_task_exposure_metrics(record, propensity_floor=0.1)
    assert stricter.propensity.low_propensity_count == 2  # 0.005 and 0.05


def test_inverse_propensity_ceiling_threshold_configurable():
    # inverse propensities: 1/0.005=200, 1/0.05=20, 1/0.5=2
    record = _task_record(
        "task_23", {"A": 3.0, "B": 2.0, "C": 1.0}, exposed_worker_ids=["A", "B", "C"],
        top_n=3, propensities=[0.005, 0.05, 0.5],
    )
    default = compute_task_exposure_metrics(record)  # default ceiling 100.0
    assert default.propensity.high_inverse_propensity_count == 1  # only 200
    assert default.propensity.fraction_high_inverse_propensity == pytest.approx(1.0 / 3.0)

    looser = compute_task_exposure_metrics(record, inverse_propensity_ceiling=250.0)
    assert looser.propensity.high_inverse_propensity_count == 0


def test_default_thresholds_are_exposed_as_constants():
    assert DEFAULT_PROPENSITY_FLOOR == pytest.approx(0.01)
    assert DEFAULT_INVERSE_PROPENSITY_CEILING == pytest.approx(100.0)


def test_invalid_threshold_arguments_fail():
    record = _task_record("task_24", {"A": 1.0}, exposed_worker_ids=["A"])
    with pytest.raises(ValueError, match="propensity_floor"):
        compute_task_exposure_metrics(record, propensity_floor=0.0)
    with pytest.raises(ValueError, match="propensity_floor"):
        compute_task_exposure_metrics(record, propensity_floor=1.5)
    with pytest.raises(ValueError, match="inverse_propensity_ceiling"):
        compute_task_exposure_metrics(record, inverse_propensity_ceiling=0.5)


# ===========================================================================
# Quantile diagnostics (#31)
# ===========================================================================

def test_quantile_diagnostics_p50_is_median():
    record = _task_record(
        "task_25", {"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0}, exposed_worker_ids=["A", "B", "C", "D"],
        top_n=4, propensities=[0.1, 0.2, 0.3, 0.4],
    )
    m = compute_task_exposure_metrics(record)
    q = m.propensity.propensity_quantiles
    assert q.p50 == pytest.approx(0.25)  # median of [0.1, 0.2, 0.3, 0.4]
    assert q.p01 <= q.p05 <= q.p25 <= q.p50 <= q.p75 <= q.p95 <= q.p99
    inv_q = m.propensity.inverse_propensity_quantiles
    assert inv_q.p01 <= inv_q.p05 <= inv_q.p25 <= inv_q.p50 <= inv_q.p75 <= inv_q.p95 <= inv_q.p99


# ===========================================================================
# Policy ID preservation (#32)
# ===========================================================================

def test_policy_id_is_preserved_per_task():
    record_1 = _task_record("task_26", {"A": 1.0}, exposed_worker_ids=[], policy_id="baseline_v1")
    record_2 = _task_record("task_27", {"B": 1.0}, exposed_worker_ids=[], policy_id="policy_v2")
    m1 = compute_task_exposure_metrics(record_1)
    m2 = compute_task_exposure_metrics(record_2)
    assert m1.policy_id == "baseline_v1"
    assert m2.policy_id == "policy_v2"


# ===========================================================================
# Regression / existing behavior (#33)
# ===========================================================================

def test_existing_evaluation_input_construction_unaffected():
    """Sanity: evaluation.harness's own pipeline still behaves exactly as
    before this milestone -- this module only reads EvaluationInput, never
    changes how it is built."""
    ranking = _ranking("task_x", {"A": 2.0, "B": 1.0}, top_n=2)
    exposure = _exposure("task_x", ["B"])
    record = build_task_evaluation_record(ranking, exposure, [])
    rows = {c.worker_id: c for c in record.candidates}
    assert rows["A"].exposed is False and rows["A"].propensity is None
    assert rows["B"].exposed is True and rows["B"].propensity is not None


def test_public_api_surface_present():
    for name in (ExposureCounts, ExposureRates, PropensityQuantiles, PropensityDiagnostics,
                 TaskExposureMetrics, ExposureMetrics, compute_task_exposure_metrics,
                 compute_exposure_metrics):
        assert name is not None
