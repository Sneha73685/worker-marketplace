"""
Marketplace M9, Phase 1: customer ratings' schema and database layer
(marketplace/schema_feedback.sql, marketplace/db.py). A customer may rate
their own COMPLETED request once; the rating is immutable, names the
request's own customer and the worker who completed it, and changes nothing
else -- not the lifecycle, the M6 ledger, the outcome report or M8's
contact disclosure.

Against temporary SQLite files only -- never instance/marketplace.db.
"""

import hashlib
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pytest

from marketplace import db, lifecycle, outcomes

HASH = "scrypt:32768:8:1$salt$0123456789abcdef"  # opaque to the data layer
REPORT_TIME = datetime(2026, 10, 13, 12, 0, tzinfo=timezone.utc)

# SHA-256 of the M5, M6 and M8 schema files: M9 adds its own file and changes none.
M5_SCHEMA_SHA256 = "eacf264c23ff8c53a706f3a9f6bca4677c3534ff4ffba92a154cefe9f75f1835"
M6_EVENTS_SCHEMA_SHA256 = "5894c0b7959436e5dac1f5025f9ad70c74dde175a69c4527ce9efe634b24700d"
M8_HANDOFF_SCHEMA_SHA256 = "f0e8a095f4006a48b05909ddbfc1c7de090e3f1edbaa9a40b56471a2b2cc5314"


def _eligible(service_request, worker):
    return True


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "marketplace.db"
    db.init_db(path)
    return path


def _account(db_path, role, phone, profile):
    with db.transaction(db_path, immediate=True) as conn:
        return db.create_account_with_profile(conn, role=role, phone=phone, password_hash=HASH, profile=profile)


def _worker(db_path, phone, name="Ravi"):
    return _account(db_path, "worker", phone, {
        "name": name, "zone_id": "koramangala", "service_radius_km": 8, "category_id": "electrical",
        "years_experience": 6, "price": 400,
    })["profile"]


@pytest.fixture
def customer(db_path):
    return _account(db_path, "customer", "9800000000", {"name": "Asha", "zone_id": "koramangala"})["profile"]


@pytest.fixture
def other_customer(db_path):
    return _account(db_path, "customer", "9800000009", {"name": "Meera", "zone_id": "koramangala"})["profile"]


@pytest.fixture
def worker(db_path):
    return _worker(db_path, "9811111111")


@pytest.fixture
def other_worker(db_path):
    return _worker(db_path, "9822222222", name="Kiran")


def _new_request(db_path, customer):
    with db.transaction(db_path) as conn:
        return db.create_service_request(
            conn, customer_id=customer["id"], description="Ceiling fan sparks", zone_id="koramangala",
            category_id="electrical", actor_role=db.ACTOR_CUSTOMER,
        )


def _request_worker(db_path, request, worker):
    with db.transaction(db_path, immediate=True) as conn:
        return db.request_worker(conn, request["id"], worker["id"], is_eligible=_eligible)


def _accept(db_path, request, worker):
    with db.transaction(db_path, immediate=True) as conn:
        return db.accept_service_request(conn, request["id"], worker["id"], share_contact=True, contact_phone=worker["phone"])


def _complete(db_path, request, worker):
    with db.transaction(db_path, immediate=True) as conn:
        return db.complete_service_request(conn, request["id"], worker["id"])


def _cancel(db_path, request):
    with db.transaction(db_path, immediate=True) as conn:
        return db.cancel_service_request(conn, request["id"])


def _request_in(db_path, customer, worker, status):
    """A request of `customer`'s brought to `status` through the product's
    own operations (CANCELLED: cancelled after acceptance)."""
    request = _new_request(db_path, customer)
    if status == lifecycle.OPEN:
        return request
    _request_worker(db_path, request, worker)
    if status == lifecycle.REQUESTED:
        return request
    _accept(db_path, request, worker)
    if status == lifecycle.ACCEPTED:
        return request
    if status == lifecycle.CANCELLED:
        return _cancel(db_path, request)
    return _complete(db_path, request, worker)


@pytest.fixture
def completed(db_path, customer, worker):
    return _request_in(db_path, customer, worker, lifecycle.COMPLETED)


def _submit(db_path, request, customer, score, comment=None):
    with db.transaction(db_path, immediate=True) as conn:
        return db.submit_rating(conn, request["id"], customer["id"], score=score, comment=comment)


def _state(db_path):
    """Every row of every table."""
    with closing(sqlite3.connect(db_path)) as conn:
        tables = [row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
        return {table: sorted(conn.execute(f"SELECT * FROM {table}").fetchall()) for table in tables}


def _rows(db_path):
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute("SELECT * FROM service_request_rating ORDER BY request_id")]


def _raw_insert(db_path, **overrides):
    """Insert straight into the table, bypassing submit_rating."""
    row = {"comment": None, "created_at": "2026-10-13T10:00:00+00:00", **overrides}
    with db.transaction(db_path) as conn:
        conn.execute(
            """INSERT INTO service_request_rating (request_id, customer_id, worker_id, score, comment, created_at)
               VALUES (:request_id, :customer_id, :worker_id, :score, :comment, :created_at)""",
            row,
        )


def _valid_raw(request, customer, worker, **overrides):
    return {"request_id": request["id"], "customer_id": customer["id"], "worker_id": worker["id"], "score": 4, **overrides}


# ---------------------------------------------------------------------------
# Schema and initialization
# ---------------------------------------------------------------------------

def test_existing_schema_files_are_unchanged():
    assert hashlib.sha256(db.SCHEMA_PATH.read_bytes()).hexdigest() == M5_SCHEMA_SHA256
    assert hashlib.sha256(db.EVENTS_SCHEMA_PATH.read_bytes()).hexdigest() == M6_EVENTS_SCHEMA_SHA256
    assert hashlib.sha256(db.HANDOFF_SCHEMA_PATH.read_bytes()).hexdigest() == M8_HANDOFF_SCHEMA_SHA256


def test_init_db_creates_the_rating_table_index_and_triggers(db_path):
    with db.transaction(db_path) as conn:
        names = {(row["type"], row["name"]) for row in conn.execute("SELECT type, name FROM sqlite_master")}
        columns = [(row["name"], row["notnull"], row["pk"]) for row in conn.execute("PRAGMA table_info(service_request_rating)")]
        refs = {tuple(row)[2:5] for row in conn.execute("PRAGMA foreign_key_list(service_request_rating)")}
        indexed = [row["name"] for row in conn.execute("PRAGMA index_info(service_request_rating_worker_idx)")]
    assert {
        ("table", "service_request_rating"), ("index", "service_request_rating_worker_idx"),
        ("trigger", "service_request_rating_completed_job"), ("trigger", "service_request_rating_no_update"),
        ("trigger", "service_request_rating_no_delete"),
    } <= names
    assert columns == [
        ("request_id", 1, 1), ("customer_id", 1, 0), ("worker_id", 1, 0), ("score", 1, 0), ("comment", 0, 0),
        ("created_at", 1, 0),
    ]
    assert refs == {
        ("service_request", "request_id", "id"), ("customer", "customer_id", "id"), ("worker", "worker_id", "id"),
    }
    assert indexed == ["worker_id"]


def test_init_db_is_repeatable_on_a_database_with_ratings(db_path, completed, customer):
    _submit(db_path, completed, customer, 5, "Quick and tidy")
    before = _state(db_path)
    db.init_db(db_path)
    db.init_db(db_path)
    assert _state(db_path) == before


def _m8_database(path):
    """A database with the M5, M6 and M8 schemas only (no M9 table),
    holding a COMPLETED request with its events and consent."""
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(db.SCHEMA_PATH.read_text())
    conn.executescript(db.EVENTS_SCHEMA_PATH.read_text())
    conn.executescript(db.HANDOFF_SCHEMA_PATH.read_text())
    t = "2026-09-01T10:00:00+00:00"
    conn.execute("INSERT INTO customer VALUES ('c1', 'Asha', '9800000000', 'koramangala', ?)", (t,))
    conn.execute(
        "INSERT INTO worker VALUES ('w1', 'Ravi', '9811111111', 'koramangala', 8, 'electrical', 5, 400, NULL,"
        " 'unverified', 'available', ?)", (t,),
    )
    conn.execute(
        "INSERT INTO service_request (id, customer_id, description, zone_id, status, requested_worker_id,"
        " created_at, requested_at, accepted_at, completed_at) VALUES ('r1', 'c1', 'Fan', 'koramangala',"
        " 'COMPLETED', 'w1', ?, ?, ?, ?)", (t, t, t, t),
    )
    statuses = {"created": (None, "OPEN"), "worker_requested": ("OPEN", "REQUESTED"),
                "accepted": ("REQUESTED", "ACCEPTED"), "completed": ("ACCEPTED", "COMPLETED")}
    for sequence, event_type in enumerate(statuses, start=1):
        from_status, to_status = statuses[event_type]
        conn.execute(
            "INSERT INTO service_request_event (id, request_id, sequence, event_type, from_status, to_status,"
            " worker_id, actor_role, occurred_at, worker_request_event_id) VALUES (?, 'r1', ?, ?, ?, ?, ?, ?, ?, ?)",
            (f"e{sequence}", sequence, event_type, from_status, to_status,
             None if event_type == "created" else "w1", "system", t, "e2" if sequence > 2 else None),
        )
    conn.execute("INSERT INTO assignment_contact_share VALUES ('e2', 'e3', 'r1', 'w1', ?)", (t,))
    conn.commit()
    conn.close()


def test_init_db_upgrades_an_m8_database_without_touching_its_rows(tmp_path):
    path = tmp_path / "m8.db"
    _m8_database(path)
    before = _state(path)
    assert "service_request_rating" not in before

    db.init_db(path)
    db.init_db(path)  # idempotent

    after = _state(path)
    assert after.pop("service_request_rating") == []  # nothing backfilled
    assert after == before
    with db.transaction(path) as conn:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    # The upgraded database's completed job can now be rated.
    with db.transaction(path, immediate=True) as conn:
        rating, created = db.submit_rating(conn, "r1", "c1", score=3)
    assert created and rating["score"] == 3


# ---------------------------------------------------------------------------
# Submitting a rating
# ---------------------------------------------------------------------------

def test_a_completed_job_is_rated_with_the_requests_own_customer_and_worker(db_path, completed, customer, worker):
    rating, created = _submit(db_path, completed, customer, 5, "  Fixed the fan quickly.\n")

    assert created is True
    assert set(rating) == {"request_id", "score", "comment", "created_at"}  # no customer or worker id
    assert rating["request_id"] == completed["id"]
    assert rating["score"] == 5
    assert rating["comment"] == "Fixed the fan quickly."  # surrounding whitespace removed
    assert datetime.fromisoformat(rating["created_at"]).tzinfo is not None
    assert _rows(db_path) == [{
        "request_id": completed["id"], "customer_id": customer["id"], "worker_id": worker["id"], "score": 5,
        "comment": "Fixed the fan quickly.", "created_at": rating["created_at"],
    }]
    with db.transaction(db_path) as conn:
        assert conn.execute("SELECT typeof(score) FROM service_request_rating").fetchone()[0] == "integer"


def test_the_comment_is_optional(db_path, completed, customer):
    rating, created = _submit(db_path, completed, customer, 1)
    assert created and rating["comment"] is None
    assert _rows(db_path)[0]["comment"] is None


@pytest.mark.parametrize("status", [lifecycle.OPEN, lifecycle.REQUESTED, lifecycle.ACCEPTED, lifecycle.CANCELLED])
def test_only_a_completed_request_can_be_rated(db_path, customer, worker, status):
    request = _request_in(db_path, customer, worker, status)
    before = _state(db_path)

    with pytest.raises(db.Conflict) as refused:
        _submit(db_path, request, customer, 4)

    assert refused.value.code == "request_not_completed"
    assert _state(db_path) == before


@pytest.mark.parametrize("cancelled_from", [lifecycle.OPEN, lifecycle.REQUESTED])
def test_a_request_cancelled_before_acceptance_cannot_be_rated(db_path, customer, worker, cancelled_from):
    request = _cancel(db_path, _request_in(db_path, customer, worker, cancelled_from))
    with pytest.raises(db.Conflict) as refused:
        _submit(db_path, request, customer, 4)
    assert refused.value.code == "request_not_completed"
    assert _rows(db_path) == []


def test_another_customers_request_is_not_found_and_changes_nothing(db_path, completed, other_customer):
    before = _state(db_path)
    with pytest.raises(db.NotFound) as refused:
        _submit(db_path, completed, other_customer, 5)
    assert refused.value.code == "service_request_not_found"
    assert _state(db_path) == before


def test_a_missing_request_is_the_same_not_found(db_path, customer):
    before = _state(db_path)
    with pytest.raises(db.NotFound) as refused:
        _submit(db_path, {"id": "no-such-request"}, customer, 5)
    assert refused.value.code == "service_request_not_found"
    assert _state(db_path) == before


@pytest.mark.parametrize("score", [0, 6, -1, 100, True, False, 4.0, 4.5, "4", None, [4]])
def test_scores_outside_the_integer_scale_are_refused(db_path, completed, customer, score):
    before = _state(db_path)
    with pytest.raises(db.ValidationError):
        _submit(db_path, completed, customer, score)
    assert _state(db_path) == before


@pytest.mark.parametrize("score", [1, 2, 3, 4, 5])
def test_every_score_on_the_scale_is_accepted(db_path, completed, customer, score):
    rating, created = _submit(db_path, completed, customer, score)
    assert created and rating["score"] == score


@pytest.mark.parametrize("comment", ["", "   ", "\n\t ", "　", 123, b"good", ["good"], "x" * 501, "\ud800"])
def test_blank_overlong_and_non_text_comments_are_refused(db_path, completed, customer, comment):
    before = _state(db_path)
    with pytest.raises(db.ValidationError):
        _submit(db_path, completed, customer, 4, comment)
    assert _state(db_path) == before


def test_the_comment_limit_applies_after_whitespace_is_removed(db_path, completed, customer):
    rating, _ = _submit(db_path, completed, customer, 4, "  " + "x" * 500 + "  ")
    assert rating["comment"] == "x" * 500


# Every character JavaScript's String.prototype.trim() removes -- the
# frontend reads ratings with it, so no stored comment may be blank to it.
# U+FEFF (the byte-order mark) is the one str.strip() keeps.
JS_TRIM_CHARACTERS = (
    "\t\n\x0b\x0c\r \xa0            "
    "    　﻿"
)


@pytest.mark.parametrize("comment", ["﻿", " ﻿\n", "﻿　﻿", "﻿" * 600])
def test_a_comment_of_only_byte_order_marks_and_whitespace_is_refused(db_path, completed, customer, comment):
    before = _state(db_path)
    with pytest.raises(db.ValidationError):
        _submit(db_path, completed, customer, 4, comment)
    assert _state(db_path) == before


@pytest.mark.parametrize("character", list(JS_TRIM_CHARACTERS))
def test_a_comment_blank_to_javascript_is_refused(db_path, completed, customer, character):
    before = _state(db_path)
    with pytest.raises(db.ValidationError):
        _submit(db_path, completed, customer, 4, character * 3)
    assert _state(db_path) == before


def test_a_byte_order_mark_is_trimmed_like_whitespace_but_kept_inside_text(db_path, customer, worker):
    wrapped = _request_in(db_path, customer, worker, lifecycle.COMPLETED)
    inside = _request_in(db_path, customer, worker, lifecycle.COMPLETED)
    rating, _ = _submit(db_path, wrapped, customer, 4, "﻿ Great work ﻿")
    assert rating["comment"] == "Great work"
    rating, _ = _submit(db_path, inside, customer, 4, "Go﻿od")
    assert rating["comment"] == "Go﻿od"
    # Normalized alike, so a BOM-wrapped resend is the identical rating.
    again, created = _submit(db_path, wrapped, customer, 4, "Great work﻿")
    assert created is False and again["comment"] == "Great work"
    with db.transaction(db_path) as conn:
        stored = [row["comment"] for row in conn.execute("SELECT comment FROM service_request_rating")]
    assert len(stored) == 2 and all(comment.strip(JS_TRIM_CHARACTERS) for comment in stored)


def test_the_limit_counts_text_after_byte_order_marks_are_trimmed(db_path, completed, customer):
    rating, _ = _submit(db_path, completed, customer, 4, "﻿" + "x" * 500 + "﻿")
    assert rating["comment"] == "x" * 500


def test_validation_runs_before_ownership_and_status(db_path, customer, worker, other_customer):
    """A malformed rating is a ValidationError whoever sends it, so its
    answer reveals nothing about the request."""
    open_request = _request_in(db_path, customer, worker, lifecycle.OPEN)
    for request, who in ((open_request, customer), (open_request, other_customer), ({"id": "missing"}, customer)):
        with pytest.raises(db.ValidationError):
            _submit(db_path, request, who, 9)


# ---------------------------------------------------------------------------
# Repeat submissions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("first, retry", [
    ((5, "Great work"), (5, "Great work")),
    ((5, "Great work"), (5, "  Great work \n")),  # the same once normalized
    ((2, None), (2, None)),
])
def test_an_identical_retry_returns_the_stored_rating_unchanged(db_path, completed, customer, first, retry):
    stored, created = _submit(db_path, completed, customer, *first)
    assert created is True
    before = _state(db_path)

    again, created_again = _submit(db_path, completed, customer, *retry)

    assert created_again is False
    assert again == stored  # including the original created_at
    assert _state(db_path) == before


@pytest.mark.parametrize("first, second", [
    ((5, "Great work"), (4, "Great work")),
    ((5, "Great work"), (5, "Great work!")),
    ((5, "Great work"), (5, None)),
    ((5, None), (5, "Great work")),
])
def test_a_different_second_rating_is_refused_without_changing_the_first(db_path, completed, customer, first, second):
    _submit(db_path, completed, customer, *first)
    before = _state(db_path)

    with pytest.raises(db.Conflict) as refused:
        _submit(db_path, completed, customer, *second)

    assert refused.value.code == "rating_already_submitted"
    assert _state(db_path) == before


def test_another_customer_cannot_learn_of_or_change_an_existing_rating(db_path, completed, customer, other_customer):
    _submit(db_path, completed, customer, 5, "Great work")
    before = _state(db_path)
    for score, comment in ((5, "Great work"), (1, "Bad")):  # identical and different alike
        with pytest.raises(db.NotFound):
            _submit(db_path, completed, other_customer, score, comment)
    assert _state(db_path) == before


# ---------------------------------------------------------------------------
# Database-level enforcement (bypassing submit_rating)
# ---------------------------------------------------------------------------

def test_the_database_accepts_a_valid_row(db_path, completed, customer, worker):
    _raw_insert(db_path, **_valid_raw(completed, customer, worker, comment="ok"))
    assert len(_rows(db_path)) == 1


@pytest.mark.parametrize("status", [lifecycle.OPEN, lifecycle.REQUESTED, lifecycle.ACCEPTED, lifecycle.CANCELLED])
def test_the_database_refuses_a_rating_of_a_request_that_is_not_completed(db_path, customer, worker, status):
    request = _request_in(db_path, customer, worker, status)
    with pytest.raises(sqlite3.IntegrityError, match="COMPLETED request"):
        _raw_insert(db_path, **_valid_raw(request, customer, worker))
    assert _rows(db_path) == []


def test_the_database_refuses_a_mismatched_customer_or_worker(db_path, completed, customer, worker, other_customer, other_worker):
    for overrides in ({"customer_id": other_customer["id"]}, {"worker_id": other_worker["id"]}):
        with pytest.raises(sqlite3.IntegrityError, match="its customer and its worker"):
            _raw_insert(db_path, **_valid_raw(completed, customer, worker, **overrides))
    assert _rows(db_path) == []


def test_the_database_refuses_a_rating_of_a_missing_request(db_path, customer, worker):
    with pytest.raises(sqlite3.IntegrityError):
        _raw_insert(db_path, request_id="no-such-request", customer_id=customer["id"], worker_id=worker["id"], score=4)
    assert _rows(db_path) == []


@pytest.mark.parametrize("score", [0, 6, -1, "4", 4.0, 4.5, "four", b"\x04", None])
def test_the_database_refuses_scores_of_the_wrong_value_or_storage_type(db_path, completed, customer, worker, score):
    with pytest.raises(sqlite3.IntegrityError):
        _raw_insert(db_path, **_valid_raw(completed, customer, worker, score=score))
    assert _rows(db_path) == []


@pytest.mark.parametrize("comment", ["", " ", "\t\n\r ", "x" * 501, b"blob"])
def test_the_database_refuses_blank_overlong_and_non_text_comments(db_path, completed, customer, worker, comment):
    with pytest.raises(sqlite3.IntegrityError):
        _raw_insert(db_path, **_valid_raw(completed, customer, worker, comment=comment))
    assert _rows(db_path) == []


def test_the_database_refuses_a_second_rating_of_the_same_request(db_path, completed, customer, worker):
    _submit(db_path, completed, customer, 5)
    before = _state(db_path)
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE constraint failed: service_request_rating.request_id"):
        _raw_insert(db_path, **_valid_raw(completed, customer, worker, score=1))
    assert _state(db_path) == before


@pytest.mark.parametrize("statement", [
    "UPDATE service_request_rating SET score = 1",
    "UPDATE service_request_rating SET comment = 'edited'",
    "UPDATE service_request_rating SET worker_id = worker_id",
    "DELETE FROM service_request_rating",
])
def test_ratings_cannot_be_updated_or_deleted(db_path, completed, customer, statement):
    _submit(db_path, completed, customer, 5, "Great work")
    before = _state(db_path)
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        with db.transaction(db_path) as conn:
            conn.execute(statement)
    assert _state(db_path) == before


# ---------------------------------------------------------------------------
# Reading ratings
# ---------------------------------------------------------------------------

def test_the_customer_reads_their_own_rating_only(db_path, completed, customer, other_customer):
    with db.transaction(db_path) as conn:
        assert db.get_rating_for_customer(conn, completed["id"], customer["id"]) is None  # not rated yet
    stored, _ = _submit(db_path, completed, customer, 4, "Good")
    with db.transaction(db_path) as conn:
        assert db.get_rating_for_customer(conn, completed["id"], customer["id"]) == stored
        assert db.get_rating_for_customer(conn, completed["id"], other_customer["id"]) is None
        assert db.get_rating_for_customer(conn, "no-such-request", customer["id"]) is None


def test_a_worker_sees_ratings_of_their_own_completed_jobs_only(db_path, customer, other_customer, worker, other_worker):
    mine = _request_in(db_path, customer, worker, lifecycle.COMPLETED)
    also_mine = _request_in(db_path, other_customer, worker, lifecycle.COMPLETED)
    unrated = _request_in(db_path, customer, worker, lifecycle.COMPLETED)
    theirs = _request_in(db_path, customer, other_worker, lifecycle.COMPLETED)
    first, _ = _submit(db_path, mine, customer, 5, "Great")
    second, _ = _submit(db_path, also_mine, other_customer, 2)
    _submit(db_path, theirs, customer, 1, "Late")

    with db.transaction(db_path) as conn:
        ratings = db.list_worker_job_ratings(conn, worker["id"])
        assert db.list_worker_job_ratings(conn, "no-such-worker") == {}
    assert ratings == {mine["id"]: first, also_mine["id"]: second}
    assert unrated["id"] not in ratings
    for rating in ratings.values():
        assert set(rating) == {"request_id", "score", "comment", "created_at"}


# ---------------------------------------------------------------------------
# Nothing else changes
# ---------------------------------------------------------------------------

def _report(db_path):
    with closing(outcomes.open_read_only(db_path)) as conn:
        return outcomes.build_report(conn, now=REPORT_TIME)


def _events(db_path, request):
    with db.transaction(db_path) as conn:
        return db.list_service_request_events(conn, request["id"])


def test_a_rating_changes_no_request_event_or_outcome(db_path, completed, customer, worker):
    request_before = dict(completed)
    events_before = _events(db_path, completed)
    report_before = _report(db_path)
    with db.transaction(db_path) as conn:
        history_before = db.list_worker_job_history(conn, worker["id"])

    _submit(db_path, completed, customer, 5, "Great work")

    with db.transaction(db_path) as conn:
        assert db.get_service_request(conn, completed["id"]) == request_before
        assert db.list_worker_job_history(conn, worker["id"]) == history_before
        # M8: a completed job discloses nothing, rated or not.
        assert db.get_accepted_job_worker_contact(conn, completed["id"], customer["id"]) is None
        assert db.get_accepted_job_customer(conn, completed["id"], worker["id"]) is None
    assert _events(db_path, completed) == events_before
    assert _report(db_path) == report_before


def test_a_rated_job_stays_completed_and_cannot_be_cancelled(db_path, completed, customer):
    _submit(db_path, completed, customer, 5)
    with pytest.raises(db.Conflict) as refused:
        _cancel(db_path, completed)
    assert refused.value.code == "request_not_cancellable"
    with db.transaction(db_path) as conn:
        assert db.get_service_request(conn, completed["id"])["status"] == lifecycle.COMPLETED
