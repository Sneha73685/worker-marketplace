"""
marketplace/recommender.py: real marketplace records -> the frozen
candidate filter / feature builder / injected ranker / rank_candidates.
Pure in-memory: no database, no Flask.
"""

import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from marketplace import recommender
from marketplace.recommender import (
    TASK_COLUMNS, empty_history, observable_task, observable_workers, recommend, request_snapshot,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TAXONOMY = yaml.safe_load((REPO_ROOT / "config" / "taxonomy.yaml").read_text())
ZONES = yaml.safe_load((REPO_ROOT / "config" / "zones.yaml").read_text())
PRICE_STATE = {"category_medians": {"electrical": 500.0, "plumbing": 600.0}, "global_median": 550.0}
DETOUR = 1.3
AS_OF = datetime(2026, 10, 8, 12, 0, tzinfo=timezone.utc)
YESTERDAY = (AS_OF - timedelta(days=1)).isoformat()


class StubRanker:
    """Scores from a per-worker table (default: the years_experience
    feature, log1p(years)) and keeps every feature frame it is asked to score."""

    def __init__(self, scores=None):
        self.scores = scores or {}
        self.frames = []

    def score(self, frame):
        self.frames.append(frame.copy())
        return np.array([self.scores.get(w, float(y)) for w, y in zip(frame["worker_id"], frame["years_experience"])])


def worker(category="electrical", zone="koramangala", *, radius=8.0, price=400, skills=(), verified=False, years=5,
           availability="available", created_at=YESTERDAY, bio=None):
    return {
        "id": str(uuid.uuid4()), "name": "W", "phone": "9800000000", "zone_id": zone, "service_radius_km": radius,
        "category_id": category, "years_experience": years, "price": price, "bio": bio,
        "verification_status": "verified" if verified else "unverified", "availability": availability,
        "skills": list(skills), "created_at": created_at,
    }


def service_request(category="electrical", zone="koramangala", *, budget=500, urgency=None, description="Fan wiring sparks",
                    created_at=None):
    return {
        "id": str(uuid.uuid4()), "customer_id": str(uuid.uuid4()), "description": description, "category_id": category,
        "zone_id": zone, "budget": budget, "urgency": urgency, "status": "OPEN", "requested_worker_id": None,
        "created_at": created_at or (AS_OF - timedelta(hours=2)).isoformat(),
    }


def run(request, workers, ranker=None, **kwargs):
    ranker = ranker or StubRanker()
    result = recommend(
        request, workers, ranker=ranker, fitted_price_state=PRICE_STATE, detour_factor=DETOUR, taxonomy=TAXONOMY,
        zones=ZONES, as_of=kwargs.pop("as_of", AS_OF), **kwargs,
    )
    return result, ranker


def ranked_ids(result):
    return [r["worker_id"] for r in result["ranked"]]


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------

def test_worker_conversion_matches_the_observable_schema():
    w = worker(skills=["electrical_wiring", "bridge_basic_electrical_fault_finding"], verified=True, years=7, price=450,
               bio="Wiring work")
    table = observable_workers([w])
    assert list(table.columns) == [
        "worker_id", "zone_id", "service_radius_km", "declared_category", "declared_subskill_tags",
        "years_experience", "declared_price", "verification_flag", "bio_text", "joined_at",
    ]
    row = table.iloc[0]
    assert row["worker_id"] == w["id"] and uuid.UUID(row["worker_id"])
    assert row["zone_id"] == "koramangala"
    assert row["service_radius_km"] == 8.0 and isinstance(row["service_radius_km"], float)
    assert row["declared_category"] == "electrical"
    assert list(row["declared_subskill_tags"]) == ["electrical_wiring", "bridge_basic_electrical_fault_finding"]
    assert row["years_experience"] == 7
    assert row["declared_price"] == 450.0 and isinstance(row["declared_price"], float)
    assert bool(row["verification_flag"]) is True
    assert row["bio_text"] == "Wiring work"
    assert row["joined_at"] == pd.Timestamp(YESTERDAY) and str(row["joined_at"].tz) == "UTC"


def test_worker_conversion_defaults():
    row = observable_workers([worker()]).iloc[0]
    assert bool(row["verification_flag"]) is False
    assert row["bio_text"] == ""
    assert list(row["declared_subskill_tags"]) == []


def test_request_conversion_uses_recommendation_time_as_posted_at():
    request = service_request(budget=750, urgency="urgent", created_at="2026-01-01T00:00:00+00:00")
    task = observable_task(request, AS_OF)
    assert list(task.index) == list(TASK_COLUMNS)
    assert task["task_id"] == request["id"]
    assert task["customer_id"] == request["customer_id"]
    assert task["zone_id"] == "koramangala"
    assert task["declared_category"] == "electrical"
    assert task["free_text"] == request["description"]
    assert task["urgency"] == 3
    assert task["budget"] == 750.0
    assert task["posted_at"] == pd.Timestamp(AS_OF) and str(task["posted_at"].tz) == "UTC"
    assert task["posted_at"] != pd.Timestamp(request["created_at"])


@pytest.mark.parametrize(("urgency", "level"), [("flexible", 1), ("soon", 2), ("urgent", 3), (None, None)])
def test_urgency_maps_to_the_observable_ordinal(urgency, level):
    assert observable_task(service_request(urgency=urgency), AS_OF)["urgency"] == level


def test_request_without_category_or_budget():
    task = observable_task(service_request(category=None, budget=None), AS_OF)
    assert task["declared_category"] is None
    assert task["budget"] is None


def test_non_utc_as_of_is_converted_to_utc():
    ist = timezone(timedelta(hours=5, minutes=30))
    assert observable_task(service_request(), AS_OF.astimezone(ist))["posted_at"] == pd.Timestamp(AS_OF)


@pytest.mark.parametrize("bad", ["as_of", "created_at"])
def test_naive_timestamps_are_rejected(bad):
    naive = AS_OF.replace(tzinfo=None)
    with pytest.raises(ValueError, match="timezone-aware"):
        if bad == "as_of":
            run(service_request(), [worker()], as_of=naive)
        else:
            run(service_request(), [worker(created_at=naive.isoformat())])


def test_request_snapshot_is_the_task_row_as_deterministic_json():
    request = service_request(budget=None, urgency="soon")
    snapshot = request_snapshot(request, AS_OF)
    assert snapshot == request_snapshot(dict(reversed(list(request.items()))), AS_OF)
    assert json.loads(snapshot) == {
        "task_id": request["id"], "customer_id": request["customer_id"], "zone_id": "koramangala",
        "declared_category": "electrical", "free_text": request["description"], "urgency": 2, "budget": None,
        "posted_at": AS_OF.isoformat(),
    }
    assert snapshot == json.dumps(json.loads(snapshot), sort_keys=True, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Empty history and cold-start defaults
# ---------------------------------------------------------------------------

def test_empty_history_has_exact_columns_and_types():
    history = empty_history()
    assert len(history) == 0
    assert {c: str(t) for c, t in history.dtypes.items()} == {
        "task_id": str(pd.Series(dtype=str).dtype), "worker_id": str(pd.Series(dtype=str).dtype),
        "funnel_depth": "int64", "booking_outcome": str(pd.Series(dtype=str).dtype), "rating": "float64",
    }
    assert list(history.columns) == ["task_id", "worker_id", "funnel_depth", "booking_outcome", "rating"]
    assert empty_history() is not history


def test_cold_start_history_features_come_from_the_frozen_pipeline():
    _, ranker = run(service_request(), [worker(), worker(zone="hsr_layout")])
    frame = ranker.frames[0]
    assert set(frame["smoothed_reputation"]) == {3.0}
    assert set(frame["completion_rate"]) == {0.5}
    assert set(frame["contact_booking_conversion"]) == {0.5}


def test_ranker_sees_only_the_frozen_m10_history_features():
    _, ranker = run(service_request(), [worker()])
    assert list(ranker.frames[0].columns) == [
        "task_id", "worker_id", "distance_ratio", "category_match", "lexical_overlap", "years_experience", "price_fit",
        "verification_flag", "smoothed_reputation", "completion_rate", "contact_booking_conversion",
    ]


def test_description_does_not_reach_ranking_through_lexical_overlap():
    """Known frozen limitation (docs/marketplace.md): skill ids contain "_",
    which the lexical tokenizer never produces, so overlap is always 0."""
    w = worker(skills=["electrical_wiring"])
    _, ranker = run(service_request(description="electrical_wiring electrical wiring"), [w])
    assert list(ranker.frames[0]["lexical_overlap"]) == [0.0]


# ---------------------------------------------------------------------------
# Availability and candidate filtering
# ---------------------------------------------------------------------------

def test_unavailable_workers_never_reach_the_candidate_filter(monkeypatch):
    seen = []
    real = recommender.candidate_filter.compute_candidate_pool

    def spy(task, workers, *args):
        seen.append(set(workers["worker_id"]))
        return real(task, workers, *args)

    monkeypatch.setattr(recommender.candidate_filter, "compute_candidate_pool", spy)
    available, away = worker(), worker(availability="unavailable", years=20)
    result, _ = run(service_request(), [available, away])
    assert seen == [{available["id"]}]
    assert ranked_ids(result) == [available["id"]]


def test_only_unavailable_workers_means_no_candidates():
    result, ranker = run(service_request(), [worker(availability="unavailable")])
    assert result == {"candidate_count": 0, "ranked": []}
    assert ranker.frames == []


def test_exact_category_and_bridge_skill_match():
    exact = worker("electrical")
    bridge = worker("appliance_repair", skills=["bridge_basic_electrical_fault_finding"])
    result, ranker = run(service_request("electrical"), [exact, bridge])
    assert set(ranked_ids(result)) == {exact["id"], bridge["id"]}
    match = dict(zip(ranker.frames[0]["worker_id"], ranker.frames[0]["category_match"]))
    assert match == {exact["id"]: 1.0, bridge["id"]: 0.5}


def test_wrong_category_excluded_but_no_category_admits_all():
    plumber = worker("plumbing")
    electrician = worker("electrical")
    assert ranked_ids(run(service_request("electrical"), [plumber, electrician])[0]) == [electrician["id"]]
    assert set(ranked_ids(run(service_request(None), [plumber, electrician])[0])) == {plumber["id"], electrician["id"]}


def test_service_radius_filters_by_distance():
    near = worker(zone="koramangala", radius=3)
    far_small_radius = worker(zone="whitefield", radius=3)
    far_large_radius = worker(zone="whitefield", radius=25)
    result, _ = run(service_request(zone="koramangala"), [near, far_small_radius, far_large_radius])
    assert set(ranked_ids(result)) == {near["id"], far_large_radius["id"]}


def test_joined_at_is_compared_with_recommendation_time_not_request_creation():
    request = service_request(created_at=(AS_OF - timedelta(days=3)).isoformat())
    joined_after_request = worker(created_at=(AS_OF - timedelta(days=1)).isoformat())
    joined_after_as_of = worker(created_at=(AS_OF + timedelta(minutes=1)).isoformat())
    result, _ = run(request, [joined_after_request, joined_after_as_of])
    assert ranked_ids(result) == [joined_after_request["id"]]


def test_empty_candidate_set_never_calls_the_ranker():
    result, ranker = run(service_request("painting"), [worker("plumbing"), worker("electrical")])
    assert result == {"candidate_count": 0, "ranked": []}
    assert ranker.frames == []
    assert run(service_request(), [])[0] == {"candidate_count": 0, "ranked": []}


# ---------------------------------------------------------------------------
# Price
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("price", [0, -1])
def test_price_below_one_is_rejected(price):
    with pytest.raises(ValueError, match="prices must be >= 1"):
        run(service_request(), [worker(price=price)])


def test_price_of_one_is_accepted():
    assert run(service_request(), [worker(price=1)])[0]["candidate_count"] == 1


def _price_fit(result_ranker):
    frame = result_ranker[1].frames[0]
    return dict(zip(frame["worker_id"], frame["price_fit"]))


def test_budget_price_fit_uses_the_budget():
    cheap, dear = worker(price=400), worker(price=1000)
    fit = _price_fit(run(service_request(budget=500), [cheap, dear]))
    assert fit == {cheap["id"]: 1.0, dear["id"]: 0.5}


def test_no_budget_uses_the_injected_category_median():
    w = worker(price=1000)
    assert _price_fit(run(service_request("electrical", budget=None), [w])) == {w["id"]: 0.5}


def test_no_budget_and_no_category_uses_the_injected_global_median():
    w = worker(price=1100)
    assert _price_fit(run(service_request(None, budget=None), [w])) == {w["id"]: 0.5}


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------

def test_rank_ordering_is_score_descending_then_worker_id():
    workers = [worker() for _ in range(4)]
    ids = sorted(w["id"] for w in workers)
    scores = {ids[0]: 0.2, ids[1]: 0.9, ids[2]: 0.5, ids[3]: 0.5}
    result, _ = run(service_request(), workers, ranker=StubRanker(scores))
    assert ranked_ids(result) == [ids[1], ids[2], ids[3], ids[0]]
    assert [r["rank"] for r in result["ranked"]] == [1, 2, 3, 4]
    assert [r["score"] for r in result["ranked"]] == [0.9, 0.5, 0.5, 0.2]
    assert all(isinstance(r["score"], float) for r in result["ranked"])


def test_top_n_limit_and_candidate_count():
    workers = [worker(years=y) for y in range(12)]
    result, _ = run(service_request(), workers)
    assert result["candidate_count"] == 12
    assert [r["rank"] for r in result["ranked"]] == list(range(1, 9))
    assert len(run(service_request(), workers, limit=3)[0]["ranked"]) == 3


def test_result_has_only_the_contract_fields():
    result, _ = run(service_request(), [worker()])
    assert set(result) == {"candidate_count", "ranked"}
    assert set(result["ranked"][0]) == {"worker_id", "rank", "score"}


@pytest.mark.parametrize("bad_score", [np.nan, np.inf, -np.inf])
def test_non_finite_scores_are_rejected(bad_score):
    w = worker()
    with pytest.raises(ValueError, match="non-finite"):
        run(service_request(), [w], ranker=StubRanker({w["id"]: bad_score}))


def test_wrong_number_of_scores_is_rejected():
    class ShortRanker(StubRanker):
        def score(self, frame):
            return np.array([0.5])

    with pytest.raises(ValueError):
        run(service_request(), [worker(), worker()], ranker=ShortRanker())


def test_duplicate_workers_are_rejected():
    w = worker()
    with pytest.raises(ValueError, match="duplicate"):
        run(service_request(), [w, dict(w)])


# ---------------------------------------------------------------------------
# Real M10 and research-data isolation
# ---------------------------------------------------------------------------

def _research_snapshot() -> dict:
    files = {}
    for name in ("data", "runs"):
        for path in (REPO_ROOT / name).rglob("*"):
            if path.is_file():
                stat = path.stat()
                files[str(path.relative_to(REPO_ROOT))] = (stat.st_size, stat.st_mtime_ns)
    return files


@pytest.fixture(scope="module")
def research_context():
    from demo.app import get_context
    return get_context()


def test_real_m10_ranks_real_workers_without_touching_research_data(research_context):
    ctx = research_context
    before = _research_snapshot()

    workers = [
        worker("electrical", "koramangala", years=10, verified=True, skills=["electrical_wiring"]),
        worker("electrical", "hsr_layout", price=900),
        worker("appliance_repair", "koramangala", skills=["bridge_basic_electrical_fault_finding"]),
        worker("plumbing", "koramangala"),
        worker("electrical", "koramangala", availability="unavailable"),
    ]
    result = recommend(
        service_request(), workers, ranker=ctx.ranker, fitted_price_state=ctx.fitted_price_state,
        detour_factor=ctx.detour_factor, taxonomy=ctx.taxonomy, zones=ctx.zones, as_of=AS_OF,
    )
    again = recommend(
        service_request(), workers, ranker=ctx.ranker, fitted_price_state=ctx.fitted_price_state,
        detour_factor=ctx.detour_factor, taxonomy=ctx.taxonomy, zones=ctx.zones, as_of=AS_OF,
    )

    assert result["candidate_count"] == 3
    assert set(ranked_ids(result)) == {workers[0]["id"], workers[1]["id"], workers[2]["id"]}
    assert all(0.0 <= r["score"] <= 1.0 for r in result["ranked"])
    assert ranked_ids(again) == ranked_ids(result)
    assert _research_snapshot() == before
