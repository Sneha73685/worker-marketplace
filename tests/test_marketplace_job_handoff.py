"""
Marketplace M8, Phase 1: the accepted-job handoff's schema and database
layer (marketplace/schema_handoff.sql, marketplace/db.py). A worker's
explicit consent to share their profile contact phone is recorded only
with -- and atomically with -- their acceptance of one worker-request
attempt; disclosure reads require that attempt to hold the request, ACCEPTED,
now.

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

# SHA-256 of the M5 and M6 schema files: M8 adds its own file and changes neither.
M5_SCHEMA_SHA256 = "eacf264c23ff8c53a706f3a9f6bca4677c3534ff4ffba92a154cefe9f75f1835"
M6_EVENTS_SCHEMA_SHA256 = "5894c0b7959436e5dac1f5025f9ad70c74dde175a69c4527ce9efe634b24700d"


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
    created = _account(db_path, "worker", phone, {
        "name": name, "zone_id": "koramangala", "service_radius_km": 8, "category_id": "electrical",
        "years_experience": 6, "price": 400,
    })
    return created["profile"]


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


def _accept(db_path, request, worker, *, share_contact=True):
    """Accept as the product does: consent names the profile phone shown."""
    phone = worker["phone"] if share_contact is True else None
    with db.transaction(db_path, immediate=True) as conn:
        return db.accept_service_request(conn, request["id"], worker["id"], share_contact=share_contact, contact_phone=phone)


def _accept_before_m8(db_path, request, worker):
    """The state an M6/M7 database holds for an attempt accepted before M8:
    the pre-M8 accept wrote exactly this transition and its `accepted`
    event, and no consent. M8's accept_service_request cannot produce it,
    so test data reaches it through the low-level transition primitive."""
    with db.transaction(db_path, immediate=True) as conn:
        return db.transition_service_request(conn, request["id"], lifecycle.ACCEPTED, actor_role=db.ACTOR_WORKER)


def _act(db_path, action, request, worker):
    with db.transaction(db_path, immediate=True) as conn:
        return action(conn, request["id"], worker["id"])


def _cancel(db_path, request):
    with db.transaction(db_path, immediate=True) as conn:
        return db.cancel_service_request(conn, request["id"])


def _accepted_job(db_path, customer, worker, *, share_contact=True):
    request = _new_request(db_path, customer)
    _request_worker(db_path, request, worker)
    if share_contact:
        _accept(db_path, request, worker)
    else:
        _accept_before_m8(db_path, request, worker)
    return request


def _shares(db_path):
    with db.transaction(db_path) as conn:
        return [dict(row) for row in conn.execute("SELECT * FROM assignment_contact_share ORDER BY shared_at")]


def _events(db_path, request_id):
    with db.transaction(db_path) as conn:
        return db.list_service_request_events(conn, request_id)


def _contact(db_path, request, customer):
    with db.transaction(db_path) as conn:
        return db.get_accepted_job_worker_contact(conn, request["id"], customer["id"])


def _customer_name(db_path, request, worker):
    with db.transaction(db_path) as conn:
        return db.get_accepted_job_customer(conn, request["id"], worker["id"])


def _history(db_path, worker):
    with db.transaction(db_path) as conn:
        return db.list_worker_job_history(conn, worker["id"])


def _state(db_path):
    """Every row of every table."""
    with closing(sqlite3.connect(db_path)) as conn:
        tables = [row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
        return {table: sorted(conn.execute(f"SELECT * FROM {table}").fetchall()) for table in tables}


def _report(db_path):
    with closing(outcomes.open_read_only(db_path)) as conn:
        return outcomes.build_report(conn, now=REPORT_TIME)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

def test_existing_schema_files_are_unchanged():
    assert hashlib.sha256(db.SCHEMA_PATH.read_bytes()).hexdigest() == M5_SCHEMA_SHA256
    assert hashlib.sha256(db.EVENTS_SCHEMA_PATH.read_bytes()).hexdigest() == M6_EVENTS_SCHEMA_SHA256


def test_init_db_creates_the_contact_share_table_index_and_triggers(db_path):
    with db.transaction(db_path) as conn:
        names = {(row["type"], row["name"]) for row in conn.execute("SELECT type, name FROM sqlite_master")}
        columns = [(row["name"], row["notnull"], row["pk"]) for row in conn.execute("PRAGMA table_info(assignment_contact_share)")]
        refs = {tuple(row)[2:5] for row in conn.execute("PRAGMA foreign_key_list(assignment_contact_share)")}
    assert {
        ("table", "assignment_contact_share"), ("index", "assignment_contact_share_request_idx"),
        ("trigger", "assignment_contact_share_valid_attempt"), ("trigger", "assignment_contact_share_no_update"),
        ("trigger", "assignment_contact_share_no_delete"),
    } <= names
    assert columns == [
        ("worker_request_event_id", 1, 1), ("accepted_event_id", 1, 0), ("request_id", 1, 0), ("worker_id", 1, 0),
        ("shared_at", 1, 0),
    ]
    assert refs == {
        ("service_request_event", "worker_request_event_id", "id"),
        ("service_request_event", "accepted_event_id", "id"),
        ("service_request", "request_id", "id"), ("worker", "worker_id", "id"),
    }


def _m7_database(path):
    """A database with the M5 schema and the M6 ledger only (no M8 table),
    holding an ACCEPTED request reached through the ledger, a COMPLETED one
    and a pre-ledger ACCEPTED one."""
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(db.SCHEMA_PATH.read_text())
    conn.executescript(db.EVENTS_SCHEMA_PATH.read_text())
    t = "2026-09-01T10:00:00+00:00"
    conn.execute("INSERT INTO customer VALUES ('c1', 'Asha', '9800000000', 'koramangala', ?)", (t,))
    conn.execute(
        "INSERT INTO worker VALUES ('w1', 'Ravi', '9811111111', 'koramangala', 8, 'electrical', 5, 400, NULL,"
        " 'unverified', 'available', ?)", (t,),
    )
    conn.execute(
        "INSERT INTO account (id, role, login_phone, password_hash, worker_id, created_at, updated_at)"
        " VALUES ('a1', 'worker', '9811111111', ?, 'w1', ?, ?)", (HASH, t, t),
    )
    for request_id, status, accepted, completed in (
        ("r-accepted", "ACCEPTED", t, None), ("r-completed", "COMPLETED", t, t), ("r-pre-ledger", "ACCEPTED", t, None),
    ):
        conn.execute(
            "INSERT INTO service_request (id, customer_id, description, zone_id, status, requested_worker_id,"
            " created_at, requested_at, accepted_at, completed_at) VALUES (?, 'c1', 'Fan', 'koramangala', ?, 'w1',"
            " ?, ?, ?, ?)", (request_id, status, t, t, accepted, completed),
        )
    for request_id, events in (
        ("r-accepted", ("created", "worker_requested", "accepted")),
        ("r-completed", ("created", "worker_requested", "accepted", "completed")),
    ):
        statuses = {"created": (None, "OPEN"), "worker_requested": ("OPEN", "REQUESTED"),
                    "accepted": ("REQUESTED", "ACCEPTED"), "completed": ("ACCEPTED", "COMPLETED")}
        for sequence, event_type in enumerate(events, start=1):
            from_status, to_status = statuses[event_type]
            conn.execute(
                "INSERT INTO service_request_event (id, request_id, sequence, event_type, from_status, to_status,"
                " worker_id, actor_role, occurred_at, worker_request_event_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (f"{request_id}-{sequence}", request_id, sequence, event_type, from_status, to_status,
                 None if event_type == "created" else "w1", "system", t,
                 f"{request_id}-2" if sequence > 2 else None),
            )
    conn.commit()
    conn.close()


def test_init_db_upgrades_an_m7_database_without_touching_or_backfilling(tmp_path):
    path = tmp_path / "m7.db"
    _m7_database(path)
    before = _state(path)
    assert "assignment_contact_share" not in before

    db.init_db(path)
    db.init_db(path)  # idempotent

    after = _state(path)
    assert after.pop("assignment_contact_share") == []  # nothing backfilled
    assert after.pop("service_request_rating") == []  # Marketplace M9's table, also empty
    assert after == before
    with db.transaction(path) as conn:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        # Accepted before M8, so no consent: nothing is disclosed.
        for request_id in ("r-accepted", "r-pre-ledger"):
            assert db.get_accepted_job_worker_contact(conn, request_id, "c1") is None
            assert db.get_accepted_job_customer(conn, request_id, "w1") is None


def test_init_db_is_idempotent_on_a_fresh_m8_database_with_rows(db_path, customer, worker):
    _accepted_job(db_path, customer, worker)
    before = _state(db_path)
    db.init_db(db_path)
    assert _state(db_path) == before


# ---------------------------------------------------------------------------
# Recording consent
# ---------------------------------------------------------------------------

def test_consent_is_recorded_only_with_the_acceptance_of_its_attempt(db_path, customer, worker):
    request = _new_request(db_path, customer)
    _request_worker(db_path, request, worker)
    assert _shares(db_path) == []  # requesting a worker records nothing

    accepted = _accept(db_path, request, worker)

    assert accepted["status"] == lifecycle.ACCEPTED
    events = _events(db_path, request["id"])
    attempt, acceptance = events[1], events[2]
    assert (attempt["event_type"], acceptance["event_type"]) == ("worker_requested", "accepted")
    assert _shares(db_path) == [{
        "worker_request_event_id": attempt["id"], "accepted_event_id": acceptance["id"],
        "request_id": request["id"], "worker_id": worker["id"], "shared_at": acceptance["occurred_at"],
    }]
    assert acceptance["occurred_at"] == accepted["accepted_at"]


def test_a_tracked_attempt_is_not_accepted_without_consent(db_path, customer, worker):
    request = _new_request(db_path, customer)
    _request_worker(db_path, request, worker)
    before = _state(db_path)

    with pytest.raises(db.Conflict) as refused:
        _accept(db_path, request, worker, share_contact=False)

    assert refused.value.code == "contact_share_required"
    assert _state(db_path) == before  # not accepted, no event, no consent


def test_share_contact_cannot_be_omitted(db_path, customer, worker):
    """No default: a caller that forgets the argument accepts nothing."""
    request = _new_request(db_path, customer)
    _request_worker(db_path, request, worker)
    before = _state(db_path)
    with pytest.raises(TypeError):
        _act(db_path, db.accept_service_request, request, worker)
    assert _state(db_path) == before


def test_the_caller_cannot_choose_the_consent_policy(db_path, customer, worker):
    """The old require_consent switch is gone: the policy comes from the
    ledger, not from an argument."""
    request = _new_request(db_path, customer)
    _request_worker(db_path, request, worker)
    with pytest.raises(TypeError):
        with db.transaction(db_path, immediate=True) as conn:
            db.accept_service_request(conn, request["id"], worker["id"], share_contact=False, require_consent=False)
    with db.transaction(db_path) as conn:
        assert db.get_service_request(conn, request["id"])["status"] == lifecycle.REQUESTED


def test_an_attempt_accepted_before_m8_discloses_nothing(db_path, customer, worker):
    request = _accepted_job(db_path, customer, worker, share_contact=False)
    assert _shares(db_path) == []
    assert _contact(db_path, request, customer) is None
    assert _customer_name(db_path, request, worker) is None


@pytest.mark.parametrize("value", [1, 0, "true", "false", None, [], {}])
def test_share_contact_must_be_a_boolean(db_path, customer, worker, value):
    request = _new_request(db_path, customer)
    _request_worker(db_path, request, worker)
    before = _state(db_path)
    with pytest.raises(db.ValidationError):
        _accept(db_path, request, worker, share_contact=value)
    assert _state(db_path) == before


def test_a_refused_acceptance_records_no_consent(db_path, customer, worker, other_worker):
    request = _new_request(db_path, customer)
    with pytest.raises(db.Conflict):  # still OPEN
        _accept(db_path, request, worker)
    _request_worker(db_path, request, worker)
    before = _state(db_path)
    with pytest.raises(db.Conflict):  # not this worker's
        _accept(db_path, request, other_worker)
    assert _state(db_path) == before
    _accept(db_path, request, worker)
    before = _state(db_path)
    with pytest.raises(db.Conflict):  # already accepted
        _accept(db_path, request, worker)
    with pytest.raises(db.Conflict):  # already accepted, without consent either
        _accept(db_path, request, worker, share_contact=False)
    assert _state(db_path) == before
    assert len(_shares(db_path)) == 1


def test_a_failure_after_consent_rolls_back_acceptance_and_consent_together(db_path, customer, worker):
    request = _new_request(db_path, customer)
    _request_worker(db_path, request, worker)
    before = _state(db_path)

    with pytest.raises(RuntimeError):
        with db.transaction(db_path, immediate=True) as conn:
            db.accept_service_request(conn, request["id"], worker["id"], share_contact=True, contact_phone=worker["phone"])
            assert len(conn.execute("SELECT * FROM assignment_contact_share").fetchall()) == 1
            raise RuntimeError("later failure in the caller's transaction")

    assert _state(db_path) == before
    with db.transaction(db_path) as conn:
        assert db.get_service_request(conn, request["id"])["status"] == lifecycle.REQUESTED


def test_a_failed_consent_insert_rolls_back_the_acceptance(db_path, customer, worker):
    """Neither commits alone: if the consent cannot be written, the
    acceptance and its event are undone too."""
    request = _new_request(db_path, customer)
    _request_worker(db_path, request, worker)
    before = _state(db_path)
    with closing(sqlite3.connect(db_path)) as raw:
        raw.execute(
            "CREATE TRIGGER test_refuse_share BEFORE INSERT ON assignment_contact_share"
            " BEGIN SELECT RAISE(ABORT, 'refused for the test'); END",
        )
        raw.commit()

    with pytest.raises(sqlite3.IntegrityError):
        _accept(db_path, request, worker)

    with closing(sqlite3.connect(db_path)) as raw:
        raw.execute("DROP TRIGGER test_refuse_share")
        raw.commit()
    assert _state(db_path) == before


def test_a_pre_ledger_assignment_cannot_carry_consent(tmp_path):
    path = tmp_path / "m7.db"
    _m7_database(path)
    with closing(sqlite3.connect(path)) as raw:
        raw.execute(
            "INSERT INTO service_request (id, customer_id, description, zone_id, status, requested_worker_id,"
            " created_at, requested_at) VALUES ('r-requested', 'c1', 'Plug', 'koramangala', 'REQUESTED', 'w1', 't', 't')",
        )
        raw.commit()
    db.init_db(path)
    before = _state(path)

    with pytest.raises(db.Conflict) as refused:
        with db.transaction(path, immediate=True) as conn:
            db.accept_service_request(conn, "r-requested", "w1", share_contact=True, contact_phone="9811111111")

    assert refused.value.code == "contact_share_unavailable"
    assert _state(path) == before  # not accepted either
    with db.transaction(path, immediate=True) as conn:  # accepting without consent still works
        assert db.accept_service_request(conn, "r-requested", "w1", share_contact=False)["status"] == lifecycle.ACCEPTED
    with db.transaction(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM assignment_contact_share").fetchone()[0] == 0  # nothing fabricated
        assert db.get_accepted_job_worker_contact(conn, "r-requested", "c1") is None
        assert db.get_accepted_job_customer(conn, "r-requested", "w1") is None
    with closing(sqlite3.connect(path)) as raw:
        events = raw.execute(
            "SELECT event_type, worker_request_event_id FROM service_request_event WHERE request_id = 'r-requested'",
        ).fetchall()
    assert events == [("accepted", None)]  # partial history, as before M8


# ---------------------------------------------------------------------------
# Consent names the phone the worker was shown
# ---------------------------------------------------------------------------

def test_consent_succeeds_for_the_current_profile_phone(db_path, customer, worker):
    request = _new_request(db_path, customer)
    _request_worker(db_path, request, worker)
    with db.transaction(db_path, immediate=True) as conn:
        accepted = db.accept_service_request(conn, request["id"], worker["id"], share_contact=True, contact_phone="9811111111")
    assert accepted["status"] == lifecycle.ACCEPTED
    assert len(_shares(db_path)) == 1
    assert _contact(db_path, request, customer)["contact_phone"] == "9811111111"


def test_a_phone_changed_since_it_was_shown_accepts_nothing(db_path, customer, worker):
    request = _new_request(db_path, customer)
    _request_worker(db_path, request, worker)
    with db.transaction(db_path) as conn:
        db.update_worker(conn, worker["id"], phone="9833333333")  # changed after the worker saw 9811111111
    before = _state(db_path)

    with pytest.raises(db.Conflict) as refused:
        with db.transaction(db_path, immediate=True) as conn:
            db.accept_service_request(conn, request["id"], worker["id"], share_contact=True, contact_phone="9811111111")

    assert refused.value.code == "contact_phone_changed"
    assert _state(db_path) == before  # no acceptance, no event, no consent
    with db.transaction(db_path) as conn:
        current = db.get_service_request(conn, request["id"])
    assert (current["status"], current["requested_worker_id"], current["accepted_at"]) == (lifecycle.REQUESTED, worker["id"], None)
    assert [event["event_type"] for event in _events(db_path, request["id"])] == ["created", "worker_requested"]
    # Consent to the number now on the profile goes through.
    with db.transaction(db_path, immediate=True) as conn:
        db.accept_service_request(conn, request["id"], worker["id"], share_contact=True, contact_phone="9833333333")
    assert _contact(db_path, request, customer)["contact_phone"] == "9833333333"


def test_the_phone_must_match_exactly(db_path, customer, worker):
    """The worker is shown the stored value itself; another spelling of it
    is not what they were shown."""
    request = _new_request(db_path, customer)
    _request_worker(db_path, request, worker)
    for spelling in ("98111-11111", " 9811111111", "+919811111111"):
        with pytest.raises(db.Conflict, match="changed"):
            with db.transaction(db_path, immediate=True) as conn:
                db.accept_service_request(conn, request["id"], worker["id"], share_contact=True, contact_phone=spelling)
    assert _shares(db_path) == []


@pytest.mark.parametrize("phone", [None, "", 9811111111, ["9811111111"]])
def test_consent_needs_the_phone_as_a_string(db_path, customer, worker, phone):
    request = _new_request(db_path, customer)
    _request_worker(db_path, request, worker)
    before = _state(db_path)
    with pytest.raises(db.ValidationError):
        with db.transaction(db_path, immediate=True) as conn:
            db.accept_service_request(conn, request["id"], worker["id"], share_contact=True, contact_phone=phone)
    assert _state(db_path) == before


def test_accepting_without_sharing_takes_no_phone(tmp_path):
    path = tmp_path / "m7.db"
    _m7_database(path)
    with closing(sqlite3.connect(path)) as raw:
        raw.execute(
            "INSERT INTO service_request (id, customer_id, description, zone_id, status, requested_worker_id,"
            " created_at, requested_at) VALUES ('r-requested', 'c1', 'Plug', 'koramangala', 'REQUESTED', 'w1', 't', 't')",
        )
        raw.commit()
    db.init_db(path)
    before = _state(path)
    with pytest.raises(db.ValidationError):
        with db.transaction(path, immediate=True) as conn:
            db.accept_service_request(conn, "r-requested", "w1", share_contact=False, contact_phone="9811111111")
    assert _state(path) == before
    with db.transaction(path, immediate=True) as conn:
        assert db.accept_service_request(conn, "r-requested", "w1", share_contact=False)["status"] == lifecycle.ACCEPTED
    with db.transaction(path) as conn:
        assert db.get_accepted_job_worker_contact(conn, "r-requested", "c1") is None
        assert db.get_accepted_job_customer(conn, "r-requested", "w1") is None


def test_a_legacy_assignment_is_unavailable_before_any_phone_comparison(tmp_path):
    path = tmp_path / "m7.db"
    _m7_database(path)
    with closing(sqlite3.connect(path)) as raw:
        raw.execute(
            "INSERT INTO service_request (id, customer_id, description, zone_id, status, requested_worker_id,"
            " created_at, requested_at) VALUES ('r-requested', 'c1', 'Plug', 'koramangala', 'REQUESTED', 'w1', 't', 't')",
        )
        raw.commit()
    db.init_db(path)
    with pytest.raises(db.Conflict) as refused:
        with db.transaction(path, immediate=True) as conn:
            db.accept_service_request(conn, "r-requested", "w1", share_contact=True, contact_phone="0000000000")
    assert refused.value.code == "contact_share_unavailable"


def test_a_phone_change_after_acceptance_changes_what_the_customer_sees(db_path, customer, worker):
    """Consent binds the acceptance to the number shown; afterwards the
    customer sees the worker's current profile phone (documented in the
    consent wording)."""
    request = _accepted_job(db_path, customer, worker)
    with db.transaction(db_path) as conn:
        db.update_worker(conn, worker["id"], phone="9844444444")
    assert _contact(db_path, request, customer)["contact_phone"] == "9844444444"


# ---------------------------------------------------------------------------
# Database constraints
# ---------------------------------------------------------------------------

def test_consents_are_append_only(db_path, customer, worker):
    _accepted_job(db_path, customer, worker)
    with closing(sqlite3.connect(db_path)) as raw:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            raw.execute("UPDATE assignment_contact_share SET shared_at = 'x'")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            raw.execute("DELETE FROM assignment_contact_share")
    assert len(_shares(db_path)) == 1


def test_an_attempt_cannot_have_two_consents(db_path, customer, worker):
    _accepted_job(db_path, customer, worker)
    (share,) = _shares(db_path)
    with closing(sqlite3.connect(db_path)) as raw:
        raw.execute("PRAGMA foreign_keys = ON")
        with pytest.raises(sqlite3.IntegrityError, match="UNIQUE|PRIMARY KEY"):
            raw.execute(
                "INSERT INTO assignment_contact_share VALUES (?, ?, ?, ?, ?)",
                tuple(share[k] for k in ("worker_request_event_id", "accepted_event_id", "request_id", "worker_id", "shared_at")),
            )


def test_a_consent_must_name_an_attempt_and_its_own_acceptance(db_path, customer, worker, other_worker):
    first = _accepted_job(db_path, customer, worker, share_contact=False)
    second = _new_request(db_path, customer)
    _request_worker(db_path, second, other_worker)
    created, attempt, acceptance = _events(db_path, first["id"])
    other_attempt = _events(db_path, second["id"])[1]
    good = {
        "worker_request_event_id": attempt["id"], "accepted_event_id": acceptance["id"], "request_id": first["id"],
        "worker_id": worker["id"], "shared_at": acceptance["occurred_at"],
    }
    bad_rows = [
        good | {"worker_request_event_id": created["id"]},  # not a worker_requested event
        good | {"accepted_event_id": attempt["id"]},  # not an accepted event
        good | {"worker_request_event_id": other_attempt["id"]},  # another request's attempt
        good | {"worker_id": other_worker["id"]},  # another worker
        good | {"shared_at": "2000-01-01T00:00:00+00:00"},  # not the acceptance's instant
    ]
    with closing(sqlite3.connect(db_path)) as raw:
        raw.execute("PRAGMA foreign_keys = ON")
        for row in bad_rows:
            with pytest.raises(sqlite3.IntegrityError, match="its own acceptance"):
                raw.execute(
                    "INSERT INTO assignment_contact_share VALUES (:worker_request_event_id, :accepted_event_id,"
                    " :request_id, :worker_id, :shared_at)", row,
                )
        raw.execute(
            "INSERT INTO assignment_contact_share VALUES (:worker_request_event_id, :accepted_event_id,"
            " :request_id, :worker_id, :shared_at)", good,
        )  # the consistent row is accepted
        raw.rollback()


# ---------------------------------------------------------------------------
# Disclosure reads
# ---------------------------------------------------------------------------

def test_an_accepted_consented_job_discloses_to_its_two_parties_only(
    db_path, customer, other_customer, worker, other_worker,
):
    request = _accepted_job(db_path, customer, worker)

    assert _contact(db_path, request, customer) == {
        "request_id": request["id"], "worker_id": worker["id"], "contact_phone": "9811111111",
    }
    assert _customer_name(db_path, request, worker) == {"request_id": request["id"], "customer_name": "Asha"}
    assert _contact(db_path, request, other_customer) is None
    assert _customer_name(db_path, request, other_worker) is None
    assert _contact(db_path, {"id": "missing"}, customer) is None
    assert _customer_name(db_path, {"id": "missing"}, worker) is None


def test_the_contact_is_the_current_profile_phone_not_the_login_phone(db_path, customer, worker):
    request = _accepted_job(db_path, customer, worker)
    with db.transaction(db_path) as conn:
        db.update_worker(conn, worker["id"], phone="9833333333")
        login_phone = db.get_account_for_profile(conn, "worker", worker["id"])["login_phone"]
    assert login_phone == "9811111111"
    assert _contact(db_path, request, customer)["contact_phone"] == "9833333333"


def test_a_disabled_worker_account_stops_contact_disclosure(db_path, customer, worker):
    request = _accepted_job(db_path, customer, worker)
    with db.transaction(db_path) as conn:
        account = db.get_account_for_profile(conn, "worker", worker["id"])
        db.disable_account(conn, account["id"])
    assert _contact(db_path, request, customer) is None


def test_availability_does_not_affect_an_accepted_handoff(db_path, customer, worker):
    request = _accepted_job(db_path, customer, worker)
    with db.transaction(db_path) as conn:
        db.update_worker(conn, worker["id"], availability="unavailable")
    assert _contact(db_path, request, customer) is not None


def test_requested_but_not_accepted_discloses_nothing(db_path, customer, worker):
    request = _new_request(db_path, customer)
    _request_worker(db_path, request, worker)
    assert _contact(db_path, request, customer) is None
    assert _customer_name(db_path, request, worker) is None


@pytest.mark.parametrize("finish", ["complete", "cancel"])
def test_completion_or_cancellation_ends_disclosure(db_path, customer, worker, finish):
    request = _accepted_job(db_path, customer, worker)
    if finish == "complete":
        _act(db_path, db.complete_service_request, request, worker)
    else:
        _cancel(db_path, request)
    assert len(_shares(db_path)) == 1  # the consent stays on record
    assert _contact(db_path, request, customer) is None
    assert _customer_name(db_path, request, worker) is None


def test_decline_and_reassignment_never_expose_the_previous_workers_consent(db_path, customer, worker, other_worker):
    # Attempt 1 (worker) is declined; attempt 2 (other_worker) is accepted without consent.
    request = _new_request(db_path, customer)
    _request_worker(db_path, request, worker)
    _act(db_path, db.decline_service_request, request, worker)
    _request_worker(db_path, request, other_worker)
    _accept_before_m8(db_path, request, other_worker)
    assert _contact(db_path, request, customer) is None
    assert _customer_name(db_path, request, worker) is None
    assert _customer_name(db_path, request, other_worker) is None


def test_a_consent_from_an_earlier_attempt_of_the_same_worker_does_not_carry_over(
    db_path, customer, worker, other_worker,
):
    """Consent belongs to one attempt. A request accepted with consent,
    then cancelled, can't be reopened (CANCELLED is final), so build the
    case directly: attempt 1 for `worker` is consented and ACCEPTED; the
    request row is then forced back to the same worker under a new,
    unconsented, accepted attempt -- the old consent must not apply."""
    request = _accepted_job(db_path, customer, worker)
    assert _contact(db_path, request, customer) is not None
    with closing(sqlite3.connect(db_path)) as raw:
        raw.execute("PRAGMA foreign_keys = ON")
        old_attempt = raw.execute(
            "SELECT id FROM service_request_event WHERE request_id = ? AND event_type = 'worker_requested'",
            (request["id"],),
        ).fetchone()[0]
        # A newer attempt of the same worker, as a decline + re-request + accept would leave it.
        for sequence, (event_type, from_status, to_status, link) in enumerate((
            ("declined", "REQUESTED", "OPEN", old_attempt),
            ("worker_requested", "OPEN", "REQUESTED", None),
        ), start=4):
            raw.execute(
                "INSERT INTO service_request_event (id, request_id, sequence, event_type, from_status, to_status,"
                " worker_id, actor_role, occurred_at, worker_request_event_id)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, 'system', 't', ?)",
                (f"e{sequence}", request["id"], sequence, event_type, from_status, to_status, worker["id"], link),
            )
        raw.commit()
    # The request row is still ACCEPTED by `worker`, but its current attempt is e5, which has no consent.
    assert _contact(db_path, request, customer) is None
    assert _customer_name(db_path, request, worker) is None


# ---------------------------------------------------------------------------
# Worker job history
# ---------------------------------------------------------------------------

def test_job_history_holds_only_this_workers_completed_and_assigned_cancelled_jobs(
    db_path, customer, worker, other_worker,
):
    completed = _accepted_job(db_path, customer, worker)
    _act(db_path, db.complete_service_request, completed, worker)

    cancelled_accepted = _accepted_job(db_path, customer, worker, share_contact=False)
    _cancel(db_path, cancelled_accepted)

    cancelled_requested = _new_request(db_path, customer)
    _request_worker(db_path, cancelled_requested, worker)
    _cancel(db_path, cancelled_requested)

    declined_then_cancelled = _new_request(db_path, customer)
    _request_worker(db_path, declined_then_cancelled, worker)
    _act(db_path, db.decline_service_request, declined_then_cancelled, worker)
    _cancel(db_path, declined_then_cancelled)

    declined_then_completed_by_other = _new_request(db_path, customer)
    _request_worker(db_path, declined_then_completed_by_other, worker)
    _act(db_path, db.decline_service_request, declined_then_completed_by_other, worker)
    _request_worker(db_path, declined_then_completed_by_other, other_worker)
    _accept(db_path, declined_then_completed_by_other, other_worker)
    _act(db_path, db.complete_service_request, declined_then_completed_by_other, other_worker)

    still_active = _accepted_job(db_path, customer, worker)
    open_request = _new_request(db_path, customer)
    _cancel(db_path, open_request)

    history = _history(db_path, worker)
    assert [job["id"] for job in history] == [cancelled_requested["id"], cancelled_accepted["id"], completed["id"]]
    assert [job["status"] for job in history] == ["CANCELLED", "CANCELLED", "COMPLETED"]
    assert [job["id"] for job in _history(db_path, other_worker)] == [declined_then_completed_by_other["id"]]
    assert still_active["id"] not in {job["id"] for job in history}


def test_job_history_has_no_customer_identifying_fields(db_path, customer, worker):
    request = _accepted_job(db_path, customer, worker)
    _act(db_path, db.complete_service_request, request, worker)
    (job,) = _history(db_path, worker)
    assert tuple(job) == db.WORKER_JOB_HISTORY_FIELDS
    assert "customer_id" not in job and "requested_worker_id" not in job
    assert customer["id"] not in job.values() and "Asha" not in job.values()


def test_job_history_is_empty_for_an_unknown_worker(db_path):
    assert _history(db_path, {"id": "missing"}) == []


# ---------------------------------------------------------------------------
# The M6 ledger and outcome report are unchanged
# ---------------------------------------------------------------------------

def _ledger_shape(db_path):
    with db.transaction(db_path) as conn:
        rows = conn.execute(
            "SELECT sequence, event_type, from_status, to_status, actor_role, worker_request_event_id IS NOT NULL"
            " FROM service_request_event ORDER BY occurred_at, sequence",
        )
        return [tuple(row) for row in rows]


def _scenario(db_path, share_contact):
    customer = _account(db_path, "customer", "9800000000", {"name": "Asha", "zone_id": "koramangala"})["profile"]
    worker = _worker(db_path, "9811111111")
    other = _worker(db_path, "9822222222", name="Kiran")
    completed = _accepted_job(db_path, customer, worker, share_contact=share_contact)
    _act(db_path, db.complete_service_request, completed, worker)
    cancelled = _accepted_job(db_path, customer, worker, share_contact=share_contact)
    _cancel(db_path, cancelled)
    reassigned = _new_request(db_path, customer)
    _request_worker(db_path, reassigned, worker)
    _act(db_path, db.decline_service_request, reassigned, worker)
    _request_worker(db_path, reassigned, other)
    if share_contact:
        _accept(db_path, reassigned, other)
    else:
        _accept_before_m8(db_path, reassigned, other)


def test_consent_changes_neither_the_ledger_nor_the_outcome_report(tmp_path):
    """The same jobs accepted with M8 consent, or as an M6/M7 database
    recorded them (no consent): identical ledger and outcome report."""
    with_consent, without_consent = tmp_path / "with.db", tmp_path / "without.db"
    for path, share_contact in ((with_consent, True), (without_consent, False)):
        db.init_db(path)
        _scenario(path, share_contact)

    assert len(_shares(with_consent)) == 3 and _shares(without_consent) == []
    assert _ledger_shape(with_consent) == _ledger_shape(without_consent)
    assert _report(with_consent) == _report(without_consent)
