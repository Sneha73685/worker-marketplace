"""
Idempotent service-request creation (docs/marketplace.md, "Idempotent
creation"): POST /api/marketplace/service-requests with an Idempotency-Key,
GET /api/marketplace/service-request-by-key, and the
service_request_idempotency table -- against a temporary marketplace
database.

Every scenario checks the row counts: one logical submission (one key)
never yields more than one service request.
"""

import sqlite3
import threading
import time
import uuid

import pytest
from flask import Flask

from marketplace import db, routes
from marketplace.validation import DESCRIPTION_MAX_LENGTH, ValidationError

CUSTOMERS = "/api/marketplace/customers"
REQUESTS = "/api/marketplace/service-requests"
BY_KEY = "/api/marketplace/service-request-by-key"

REQUEST_FIELDS = {
    "id", "customer_id", "description", "category_id", "zone_id", "budget", "urgency", "status",
    "requested_worker_id", "created_at", "requested_at", "accepted_at", "completed_at", "cancelled_at",
}


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "marketplace.db"
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(path))
    return path


@pytest.fixture
def client(db_path):
    from demo.app import app
    return app.test_client()


@pytest.fixture
def customer(client, customer_accounts):
    """A signed-in customer: `client` acts as it."""
    return customer_accounts.sign_up(client)


@pytest.fixture
def key():
    return str(uuid.uuid4())


def _body(customer, **overrides):
    return {"customer_id": customer["id"], "description": "Kitchen tap is leaking", "zone_id": "koramangala"} | overrides


def _post(client, body, key):
    return client.post(REQUESTS, json=body, headers={"Idempotency-Key": key})


def _lookup(client, key):
    return client.get(BY_KEY, headers={"Idempotency-Key": key})


def _counts(db_path):
    """(service requests, idempotency rows). A request rejected before it
    touched the database leaves no file at all, so make sure one exists."""
    db.init_db(db_path)
    with db.transaction(db_path) as conn:
        return (
            conn.execute("SELECT COUNT(*) FROM service_request").fetchone()[0],
            conn.execute("SELECT COUNT(*) FROM service_request_idempotency").fetchone()[0],
        )


def _assert_error(response, status, error):
    assert response.status_code == status, response.get_json()
    body = response.get_json()
    assert body["error"] == error and body["message"]
    return body


# ---------------------------------------------------------------------------
# First submission and replay
# ---------------------------------------------------------------------------

def test_first_keyed_post_creates_one_request_and_one_key_row(client, customer, key, db_path):
    response = _post(client, _body(customer, category_id="plumbing", budget=500, urgency="soon"), key)
    assert response.status_code == 201
    created = response.get_json()
    assert set(created) == REQUEST_FIELDS
    assert created["status"] == "OPEN"
    assert response.headers["Location"] == f"{REQUESTS}/{created['id']}"
    assert "Idempotent-Replayed" not in response.headers
    assert _counts(db_path) == (1, 1)
    with db.transaction(db_path) as conn:
        row = conn.execute("SELECT * FROM service_request_idempotency").fetchone()
    assert row["idempotency_key"] == key
    assert row["request_id"] == created["id"]
    assert row["payload_sha256"] == db.service_request_fingerprint(_body(customer, category_id="plumbing", budget=500, urgency="soon"))
    assert row["created_at"]


def test_matching_replay_returns_the_original_request(client, customer, key, db_path):
    created = _post(client, _body(customer), key).get_json()
    for _ in range(3):
        replay = _post(client, _body(customer), key)
        assert replay.status_code == 200
        assert replay.get_json() == created
        assert replay.headers["Idempotent-Replayed"] == "true"
        assert replay.headers["Location"] == f"{REQUESTS}/{created['id']}"
    assert _counts(db_path) == (1, 1)


def test_replay_returns_the_current_state_after_a_change(client, customer, key, db_path):
    created = _post(client, _body(customer), key).get_json()
    assert client.post(f"{REQUESTS}/{created['id']}/cancel").status_code == 200
    replay = _post(client, _body(customer), key)
    assert replay.status_code == 200
    assert replay.get_json()["id"] == created["id"]
    assert replay.get_json()["status"] == "CANCELLED"
    assert _counts(db_path) == (1, 1)


def test_a_retry_after_a_discarded_response_returns_the_original(client, customer, key, db_path):
    # The client never reads the first response (as if it were lost).
    _post(client, _body(customer), key)
    replay = _post(client, _body(customer), key)
    assert replay.status_code == 200
    with db.transaction(db_path) as conn:
        assert replay.get_json() == db.list_service_requests_for_customer(conn, customer["id"])[0]
    assert _counts(db_path) == (1, 1)


def test_commit_then_response_failure_then_replay(client, customer, key, db_path, monkeypatch):
    """The create commits before its response is built (routes._created).
    If building or delivering the response fails, the request still exists
    and a retry with the same key returns it."""
    def broken_response(*_args, **_kwargs):
        raise RuntimeError("the response was lost")

    monkeypatch.setattr(routes, "_created", broken_response)
    _assert_error(_post(client, _body(customer), key), 500, "internal_error")
    assert _counts(db_path) == (1, 1)

    replay = _post(client, _body(customer), key)
    assert replay.status_code == 200
    found = _lookup(client, key)
    assert found.status_code == 200
    assert found.get_json() == replay.get_json()
    assert _counts(db_path) == (1, 1)


# ---------------------------------------------------------------------------
# Same key, different payload
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("change", [
    {"description": "Bathroom tap is leaking"},
    {"description": "Kitchen tap is leaking "},  # strings compare exactly: no trimming
    {"zone_id": "jayanagar"},
    {"category_id": "plumbing"},
    {"budget": 500},
    {"urgency": "urgent"},
    {"surprise": True},
])
def test_same_key_with_a_different_body_is_409_and_writes_nothing(client, customer, key, db_path, change):
    created = _post(client, _body(customer), key).get_json()
    _assert_error(_post(client, _body(customer, **change), key), 409, "idempotency_key_reused")
    assert _counts(db_path) == (1, 1)
    with db.transaction(db_path) as conn:
        assert db.get_service_request(conn, created["id"]) == created


def test_same_key_for_another_customer_is_409(client, customer, key, db_path, customer_accounts):
    created = _post(client, _body(customer), key).get_json()
    other = customer_accounts.sign_up(client, "Bilal")
    conflict = _post(client, _body(other), key)
    _assert_error(conflict, 409, "idempotency_key_reused")
    assert created["id"] not in conflict.get_data(as_text=True)
    assert _counts(db_path) == (1, 1)


def test_omitted_optional_fields_match_explicit_nulls(client, customer, key, db_path):
    assert _post(client, _body(customer), key).status_code == 201
    explicit = _body(customer, category_id=None, budget=None, urgency=None)
    assert _post(client, explicit, key).status_code == 200

    other_key = str(uuid.uuid4())
    assert _post(client, explicit, other_key).status_code == 201
    assert _post(client, _body(customer), other_key).status_code == 200
    assert _counts(db_path) == (2, 2)


def test_numbers_compare_by_value(client, customer, key, db_path):
    assert _post(client, _body(customer, budget=500), key).status_code == 201
    assert _post(client, _body(customer, budget=500.0), key).status_code == 200
    _assert_error(_post(client, _body(customer, budget=500.5), key), 409, "idempotency_key_reused")
    assert _counts(db_path) == (1, 1)


def test_fingerprint_normalization():
    base = {"customer_id": "c", "description": "d", "zone_id": "z"}
    fingerprint = db.service_request_fingerprint(base)
    assert len(fingerprint) == 64 and int(fingerprint, 16) >= 0
    # Key order and omitted-vs-null optional fields do not matter.
    assert db.service_request_fingerprint(dict(reversed(list(base.items())))) == fingerprint
    assert db.service_request_fingerprint(base | {"budget": None, "urgency": None, "category_id": None}) == fingerprint
    # Integral floats equal their int; other floats and booleans stay distinct.
    assert db.service_request_fingerprint(base | {"budget": 5}) == db.service_request_fingerprint(base | {"budget": 5.0})
    assert db.service_request_fingerprint(base | {"budget": 5}) != db.service_request_fingerprint(base | {"budget": 5.5})
    assert db.service_request_fingerprint(base | {"budget": 1}) != db.service_request_fingerprint(base | {"budget": True})
    # A field with a null value differs from a different value; strings are exact.
    assert db.service_request_fingerprint(base | {"budget": 0}) != fingerprint
    assert db.service_request_fingerprint(base | {"description": "d "}) != fingerprint
    # Non-ASCII text and lone surrogates hash without error.
    db.service_request_fingerprint(base | {"description": "नल \ud800"})


# ---------------------------------------------------------------------------
# Header validation and the legacy path
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_key", [
    "", "not-a-uuid", "1234", "{12345678-1234-5678-1234-567812345678}", "urn:uuid:12345678-1234-5678-1234-567812345678",
    "12345678123456781234567812345678", " 12345678-1234-5678-1234-567812345678", "12345678-1234-5678-1234-5678123456789",
])
def test_malformed_keys_are_400_and_write_nothing(client, customer, db_path, bad_key):
    _assert_error(_post(client, _body(customer), bad_key), 400, "invalid_idempotency_key")
    _assert_error(_lookup(client, bad_key), 400, "invalid_idempotency_key")
    assert _counts(db_path) == (0, 0)


def test_keys_are_case_insensitive_and_stored_lowercase(client, customer, key, db_path):
    created = _post(client, _body(customer), key.upper())
    assert created.status_code == 201
    assert _post(client, _body(customer), key).status_code == 200
    assert _lookup(client, key.upper()).get_json() == created.get_json()
    with db.transaction(db_path) as conn:
        assert conn.execute("SELECT idempotency_key FROM service_request_idempotency").fetchone()[0] == key


def test_header_is_checked_before_the_body(client, customer, db_path):
    response = client.post(REQUESTS, data="not json", content_type="application/json", headers={"Idempotency-Key": "nope"})
    _assert_error(response, 400, "invalid_idempotency_key")
    response = client.post(REQUESTS, data="not json", content_type="application/json", headers={"Idempotency-Key": str(uuid.uuid4())})
    _assert_error(response, 400, "malformed_request")
    assert _counts(db_path) == (0, 0)


def test_a_non_object_body_is_400_even_for_a_committed_key(client, customer, key, db_path):
    """Steps 1-2 (header, JSON object) come before the lookup, so their 400s
    say nothing about the key: here it IS committed."""
    _post(client, _body(customer), key)
    response = client.post(REQUESTS, json=[_body(customer)], headers={"Idempotency-Key": key})
    _assert_error(response, 400, "malformed_request")
    assert _counts(db_path) == (1, 1)


def test_without_the_header_creation_is_not_idempotent(client, customer, db_path):
    first = client.post(REQUESTS, json=_body(customer))
    second = client.post(REQUESTS, json=_body(customer))
    assert first.status_code == second.status_code == 201
    assert first.get_json()["id"] != second.get_json()["id"]
    assert "Idempotent-Replayed" not in second.headers
    assert _counts(db_path) == (2, 0)


# ---------------------------------------------------------------------------
# Validation order: the key is looked up before the body is validated
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("change, error", [
    ({"surprise": 1}, "unknown_field"),
    ({"status": "OPEN"}, "read_only_field"),
    ({"description": None}, "invalid_field"),
    ({"description": "x" * (DESCRIPTION_MAX_LENGTH + 1)}, "invalid_field"),
    ({"zone_id": "atlantis"}, "invalid_field"),
    ({"budget": -5}, "invalid_field"),
    ({"budget": 5.5}, "invalid_field"),
    ({"urgency": "yesterday"}, "invalid_field"),
])
def test_invalid_body_with_a_new_key_leaves_no_key_row(client, customer, key, db_path, change, error):
    _assert_error(_post(client, _body(customer, **change), key), 400, error)
    _assert_error(_post(client, _body(customer, **change), key), 400, error)  # deterministic
    assert _counts(db_path) == (0, 0)
    _assert_error(_lookup(client, key), 404, "idempotency_key_not_found")
    # Nothing was recorded, so the key is still free.
    assert _post(client, _body(customer), key).status_code == 201
    assert _counts(db_path) == (1, 1)


def test_missing_field_with_a_new_key_leaves_no_key_row(client, customer, key, db_path):
    body = _body(customer)
    del body["zone_id"]
    _assert_error(_post(client, body, key), 400, "missing_fields")
    assert _counts(db_path) == (0, 0)


# An unpaired UTF-16 surrogate: valid JSON that Python decodes, but not
# encodable as UTF-8, so SQLite could not store it.
LONE_SURROGATE_DESCRIPTION = "Kitchen tap \\ud800 is leaking"


def _post_raw_description(client, customer, description_json: str, key=None):
    raw = '{"customer_id": "%s", "description": "%s", "zone_id": "koramangala"}' % (customer["id"], description_json)
    headers = {"Idempotency-Key": key} if key else {}
    return client.post(REQUESTS, data=raw, content_type="application/json", headers=headers)


def test_a_lone_surrogate_with_a_new_key_is_a_definite_400_and_writes_nothing(client, customer, key, db_path):
    for _ in range(2):  # the retry with the same key and body is rejected the same way, never a 500
        body = _assert_error(_post_raw_description(client, customer, LONE_SURROGATE_DESCRIPTION, key), 400, "invalid_field")
        assert "description" in body["message"]
    assert _counts(db_path) == (0, 0)
    _assert_error(_lookup(client, key), 404, "idempotency_key_not_found")
    # Nothing was recorded, so the key is still free for a valid body.
    assert _post(client, _body(customer), key).status_code == 201
    assert _counts(db_path) == (1, 1)


def test_a_lone_surrogate_without_a_key_is_400_and_writes_nothing(client, customer, db_path):
    _assert_error(_post_raw_description(client, customer, LONE_SURROGATE_DESCRIPTION), 400, "invalid_field")
    assert _counts(db_path) == (0, 0)


@pytest.mark.parametrize("description", [
    "Geyser not heating — need help soon",
    "पाइप लीक हो रहा है, कृपया जल्दी आएं",
    "Bathroom tap leaking 🚿💧",
    "Café sink blocked",
])
def test_valid_unicode_descriptions_are_created_and_replayed(client, customer, key, db_path, description):
    created = _post(client, _body(customer, description=description), key)
    assert created.status_code == 201
    assert created.get_json()["description"] == description
    replayed = _post(client, _body(customer, description=description), key)
    assert replayed.status_code == 200 and replayed.get_json()["id"] == created.get_json()["id"]
    assert _counts(db_path) == (1, 1)


def test_another_customer_id_leaves_no_key_row(client, customer, key, db_path):
    _assert_error(_post(client, _body({"id": str(uuid.uuid4())}), key), 403, "customer_mismatch")
    _assert_error(_post(client, _body({"id": 42}), key), 403, "customer_mismatch")
    assert _counts(db_path) == (0, 0)
    assert _post(client, _body(customer), key).status_code == 201
    assert _counts(db_path) == (1, 1)


@pytest.mark.parametrize("change", [{"surprise": 1}, {"status": "OPEN"}, {"zone_id": "atlantis"}, {"budget": -5}])
def test_a_committed_key_is_checked_before_validation(client, customer, key, db_path, change):
    """For a committed key, a different body is always 409 -- never the 400
    the same body would get under a new key."""
    _post(client, _body(customer), key)
    _assert_error(_post(client, _body(customer, **change), key), 409, "idempotency_key_reused")


def test_a_committed_key_with_a_missing_field_is_409(client, customer, key, db_path):
    _post(client, _body(customer), key)
    body = _body(customer)
    del body["description"]
    _assert_error(_post(client, body, key), 409, "idempotency_key_reused")
    assert _counts(db_path) == (1, 1)


def test_a_committed_key_replays_even_if_validation_rules_change(client, customer, key, db_path, monkeypatch):
    created = _post(client, _body(customer), key).get_json()

    def reject_everything(_request):
        raise ValidationError("rules changed")

    monkeypatch.setattr(db, "validate_service_request", reject_everything)
    replay = _post(client, _body(customer), key)
    assert replay.status_code == 200
    assert replay.get_json() == created
    # ...while a new key is validated under the new rules.
    _assert_error(_post(client, _body(customer), str(uuid.uuid4())), 400, "invalid_field")
    assert _counts(db_path) == (1, 1)


# ---------------------------------------------------------------------------
# Lookup endpoint
# ---------------------------------------------------------------------------

def test_lookup_finds_the_committed_request(client, customer, key):
    created = _post(client, _body(customer), key).get_json()
    found = _lookup(client, key)
    assert found.status_code == 200
    assert found.get_json() == created
    assert set(found.get_json()) == REQUEST_FIELDS
    assert found.headers["Cache-Control"] == "no-store"


def test_lookup_of_an_unknown_key_is_404_and_creates_nothing(client, customer, key, db_path):
    response = _lookup(client, key)
    _assert_error(response, 404, "idempotency_key_not_found")
    assert response.headers["Cache-Control"] == "no-store"
    assert _counts(db_path) == (0, 0)


def test_lookup_needs_the_header_not_the_url(client, customer, key):
    _post(client, _body(customer), key)
    response = client.get(BY_KEY)
    _assert_error(response, 400, "missing_idempotency_key")
    assert response.headers["Cache-Control"] == "no-store"
    _assert_error(client.get(f"{BY_KEY}?idempotency_key={key}"), 400, "missing_idempotency_key")
    assert client.get(f"{BY_KEY}/{key}").status_code == 404


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
def test_lookup_allows_only_get(client, key, method):
    response = client.open(BY_KEY, method=method, headers={"Idempotency-Key": key})
    _assert_error(response, 405, "method_not_allowed")
    assert response.headers["Allow"] == "GET"


def test_lookup_404_then_same_key_retry_creates_once(client, customer, key, db_path):
    _assert_error(_lookup(client, key), 404, "idempotency_key_not_found")
    retry = _post(client, _body(customer), key)
    assert retry.status_code == 201
    assert _lookup(client, key).get_json() == retry.get_json()
    assert _counts(db_path) == (1, 1)


def test_original_post_arriving_after_a_404_and_a_retry_replays(client, customer, key, db_path):
    """The browser looked the key up (404) and retried, then the delayed
    original POST finally arrives: it converges on the retry's request."""
    _assert_error(_lookup(client, key), 404, "idempotency_key_not_found")
    retry = _post(client, _body(customer), key)
    late_original = _post(client, _body(customer), key)
    assert (retry.status_code, late_original.status_code) == (201, 200)
    assert late_original.get_json()["id"] == retry.get_json()["id"]
    assert _counts(db_path) == (1, 1)


def test_original_post_arriving_after_a_404_but_before_the_retry(client, customer, key, db_path):
    _assert_error(_lookup(client, key), 404, "idempotency_key_not_found")
    late_original = _post(client, _body(customer), key)
    retry = _post(client, _body(customer), key)
    assert (late_original.status_code, retry.status_code) == (201, 200)
    assert retry.get_json()["id"] == late_original.get_json()["id"]
    assert _counts(db_path) == (1, 1)


# ---------------------------------------------------------------------------
# Concurrency, lock timeout and restarts
# ---------------------------------------------------------------------------

def test_concurrent_posts_with_one_key_create_one_request(client, customer, key, db_path, monkeypatch, customer_accounts):
    from demo.app import app

    original_create = db.create_service_request
    creations = []

    def slow_create(conn, **fields):
        creations.append(fields)
        time.sleep(0.3)  # hold the write lock while the other POST arrives
        return original_create(conn, **fields)

    monkeypatch.setattr(db, "create_service_request", slow_create)
    barrier = threading.Barrier(2)
    responses = []

    def submit():
        test_client = customer_accounts.act_as(app.test_client(), customer)
        barrier.wait()
        responses.append(_post(test_client, _body(customer), key))

    threads = [threading.Thread(target=submit) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert sorted(response.status_code for response in responses) == [200, 201]
    assert len({response.get_json()["id"] for response in responses}) == 1
    assert len(creations) == 1  # the second POST waited for the lock, then found the key
    assert _counts(db_path) == (1, 1)


def test_a_lock_timeout_writes_nothing_and_a_retry_converges(client, customer, key, db_path, monkeypatch):
    monkeypatch.setattr(db, "BUSY_TIMEOUT_SECONDS", 0.2)
    blocker = sqlite3.connect(db_path)
    blocker.execute("BEGIN IMMEDIATE")  # another writer holds the write lock
    try:
        _assert_error(_post(client, _body(customer), key), 500, "internal_error")
    finally:
        blocker.rollback()
        blocker.close()
    assert _counts(db_path) == (0, 0)

    assert _post(client, _body(customer), key).status_code == 201
    assert _post(client, _body(customer), key).status_code == 200
    assert _counts(db_path) == (1, 1)


def test_an_immediate_transaction_waits_for_the_lock_then_fails_cleanly(db_path, monkeypatch):
    db.init_db(db_path)
    monkeypatch.setattr(db, "BUSY_TIMEOUT_SECONDS", 0.1)
    blocker = sqlite3.connect(db_path)
    blocker.execute("BEGIN IMMEDIATE")
    try:
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            with db.transaction(db_path, immediate=True):
                pytest.fail("the body must not run without the write lock")
    finally:
        blocker.rollback()
        blocker.close()


def test_keys_survive_a_restart(client, customer, key, db_path, customer_accounts):
    created = _post(client, _body(customer), key).get_json()
    restarted = Flask("restarted_marketplace")
    restarted.register_blueprint(routes.marketplace_bp)
    restarted_client = customer_accounts.act_as(restarted.test_client(), customer)
    replay = _post(restarted_client, _body(customer), key)
    assert replay.status_code == 200
    assert replay.get_json() == created
    assert _lookup(restarted_client, key).get_json() == created
    assert _counts(db_path) == (1, 1)


# ---------------------------------------------------------------------------
# Database layer: atomicity, constraints, migration
# ---------------------------------------------------------------------------

def _fields(customer_id):
    return {"customer_id": customer_id, "description": "Fan is broken", "zone_id": "koramangala"}


def test_keyed_create_needs_the_callers_immediate_transaction(db_path):
    db.init_db(db_path)
    conn = db.connect(db_path)
    try:
        with pytest.raises(RuntimeError):
            db.create_keyed_service_request(conn, idempotency_key=str(uuid.uuid4()), payload_sha256="x", **_fields("c"))
    finally:
        conn.close()


def test_a_failed_key_insert_rolls_back_its_request(db_path, key):
    db.init_db(db_path)
    with db.transaction(db_path) as conn:
        customer = db.create_customer(conn, name="Asha", phone="9800000000", zone_id="koramangala")
    with db.transaction(db_path, immediate=True) as conn:
        db.create_keyed_service_request(conn, idempotency_key=key, payload_sha256="a", **_fields(customer["id"]))
    with pytest.raises(sqlite3.IntegrityError):
        with db.transaction(db_path, immediate=True) as conn:
            db.create_keyed_service_request(conn, idempotency_key=key, payload_sha256="b", **_fields(customer["id"]))
    assert _counts(db_path) == (1, 1)


def test_a_failed_request_insert_writes_no_key(db_path, key):
    db.init_db(db_path)
    with pytest.raises(sqlite3.IntegrityError):  # the customer foreign key
        with db.transaction(db_path, immediate=True) as conn:
            db.create_keyed_service_request(conn, idempotency_key=key, payload_sha256="a", **_fields(str(uuid.uuid4())))
    assert _counts(db_path) == (0, 0)


def test_key_rows_must_reference_an_existing_request(db_path, key):
    db.init_db(db_path)
    with pytest.raises(sqlite3.IntegrityError):
        with db.transaction(db_path) as conn:
            conn.execute(
                "INSERT INTO service_request_idempotency VALUES (?, ?, ?, ?)", (key, str(uuid.uuid4()), "a", "now"),
            )


def test_a_request_has_at_most_one_key(db_path):
    db.init_db(db_path)
    with db.transaction(db_path) as conn:
        customer = db.create_customer(conn, name="Asha", phone="9800000000", zone_id="koramangala")
        request = db.create_service_request(conn, **_fields(customer["id"]))
        conn.execute("INSERT INTO service_request_idempotency VALUES (?, ?, ?, ?)", (str(uuid.uuid4()), request["id"], "a", "now"))
    with pytest.raises(sqlite3.IntegrityError):
        with db.transaction(db_path) as conn:
            conn.execute(
                "INSERT INTO service_request_idempotency VALUES (?, ?, ?, ?)", (str(uuid.uuid4()), request["id"], "a", "now"),
            )


def test_init_db_upgrades_a_pre_idempotency_database(client, db_path, key, customer_accounts):
    customer = customer_accounts.sign_up(client)
    with db.transaction(db_path) as conn:
        existing = db.create_service_request(conn, **_fields(customer["id"]))
        # Reproduce a database created before this change: the new table is
        # the schema's only difference.
        conn.execute("DROP TABLE service_request_idempotency")
    with db.transaction(db_path) as conn:
        tables = {row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert "service_request_idempotency" not in tables

    db.init_db(db_path)
    db.init_db(db_path)

    with db.transaction(db_path) as conn:
        tables = {row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert "service_request_idempotency" in tables
        assert db.get_customer(conn, customer["id"]) == customer
        assert db.get_service_request(conn, existing["id"]) == existing
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        references = [tuple(row)[2:5] for row in conn.execute("PRAGMA foreign_key_list(service_request_idempotency)")]
        assert references == [("service_request", "request_id", "id")]

    created = _post(client, _body(customer), key)
    assert created.status_code == 201
    assert _post(client, _body(customer), key).status_code == 200
    assert _counts(db_path) == (2, 1)


# ---------------------------------------------------------------------------
# Response shapes are unchanged
# ---------------------------------------------------------------------------

def test_responses_never_expose_the_key_or_fingerprint(client, customer, key):
    created = _post(client, _body(customer), key)
    replay = _post(client, _body(customer), key)
    found = _lookup(client, key)
    request_id = created.get_json()["id"]
    plain = client.get(f"{REQUESTS}/{request_id}")
    listed = client.get(f"{CUSTOMERS}/{customer['id']}/service-requests").get_json()["service_requests"][0]
    fingerprint = db.service_request_fingerprint(_body(customer))
    for response in (created, replay, found, plain):
        assert set(response.get_json()) == REQUEST_FIELDS
        assert key not in response.get_data(as_text=True)
        assert fingerprint not in response.get_data(as_text=True)
    assert set(listed) == REQUEST_FIELDS
    assert created.get_json() == replay.get_json() == found.get_json() == plain.get_json() == listed
