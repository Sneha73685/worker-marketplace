"""
The authentication endpoints (/api/marketplace/auth/*), the session cookie,
request identity, and the Fetch Metadata CSRF policy on unsafe marketplace
requests -- against temporary marketplace databases, never the developer's
instance/marketplace.db.

The clock the routes read (auth.utc_now) is pinned per test; password
hashing uses a cheap pbkdf2 method (production keeps scrypt).
"""

import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
from flask import Blueprint, Flask, jsonify

from marketplace import auth, db, routes

AUTH = "/api/marketplace/auth"
BROWSER = {"Origin": "http://localhost:5173", "Sec-Fetch-Site": "same-origin"}
PASSWORD = "correct horse battery"
NOW = datetime(2026, 10, 11, 12, 0, tzinfo=timezone.utc)
COOKIE = routes.SESSION_COOKIE
TABLES = ("customer", "worker", "worker_skill", "account", "auth_session")
SECRET_KEYS = {"password", "password_hash", "token", "token_sha256", "login_phone", "phone", "session_id", "disabled_at"}

CUSTOMER = {"role": "customer", "phone": "98000 00000", "password": PASSWORD, "name": "Asha", "zone_id": "jayanagar"}
WORKER = {
    "role": "worker", "phone": "98111-11111", "password": PASSWORD, "name": "Ravi", "zone_id": "jayanagar",
    "service_radius_km": 8, "category_id": "plumbing", "years_experience": 6, "price": 400,
    "skills": ["plumbing_leak_repair"], "bio": "Pipes.",
}


class Clock:
    def __init__(self):
        self.now = NOW


@pytest.fixture
def clock(monkeypatch):
    pinned = Clock()
    monkeypatch.setattr(auth, "utc_now", lambda: pinned.now)
    return pinned


@pytest.fixture(autouse=True)
def cheap_hashing(monkeypatch):
    monkeypatch.setattr(auth, "PASSWORD_HASH_METHOD", "pbkdf2:sha256:1")


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "marketplace.db"
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(path))
    return path


@pytest.fixture
def app(db_path):
    from demo.app import app as flask_app
    return flask_app


@pytest.fixture
def client(app, clock):
    return app.test_client()


def _post(client, path, body=None, headers=BROWSER, **kwargs):
    if body is None:
        return client.post(path, headers=headers, **kwargs)
    return client.post(path, json=body, headers=headers, **kwargs)


def _signup(client, body=CUSTOMER, **overrides):
    return _post(client, f"{AUTH}/signup", {**body, **overrides})


def _login(client, phone=CUSTOMER["phone"], password=PASSWORD, **kwargs):
    return _post(client, f"{AUTH}/login", {"phone": phone, "password": password}, **kwargs)


def _session_cookies(response) -> list[dict]:
    """Every Set-Cookie for the session cookie, parsed into attributes."""
    parsed = []
    for header in response.headers.getlist("Set-Cookie"):
        name_value, *attributes = [part.strip() for part in header.split(";")]
        name, _, value = name_value.partition("=")
        if name != COOKIE:
            continue
        attrs = {"value": value}
        for attribute in attributes:
            key, _, attr_value = attribute.partition("=")
            attrs[key.lower()] = attr_value if attr_value else True
        parsed.append(attrs)
    return parsed


def _issued_token(response) -> str:
    [cookie] = _session_cookies(response)
    assert cookie.get("max-age") != "0"
    return cookie["value"]


def _cleared(response) -> bool:
    cookies = _session_cookies(response)
    return len(cookies) == 1 and cookies[0]["value"] == "" and (
        cookies[0].get("max-age") == "0" or "1970" in str(cookies[0].get("expires"))
    )


def _counts(db_path) -> dict:
    with db.transaction(db_path) as conn:
        return {table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in TABLES}


def _keys(value) -> set:
    if isinstance(value, dict):
        return set(value) | set().union(*(_keys(v) for v in value.values()))
    if isinstance(value, list):
        return set().union(*(_keys(v) for v in value)) if value else set()
    return set()


def _sessions(db_path) -> list[dict]:
    with db.transaction(db_path) as conn:
        return [dict(row) for row in conn.execute("SELECT * FROM auth_session ORDER BY created_at, id")]


def _as(client, token):
    client.set_cookie(COOKIE, token)
    return client


def _forbid_database(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the database was opened")

    monkeypatch.setattr(db, "init_db", refuse)
    monkeypatch.setattr(db, "transaction", refuse)


# ---------------------------------------------------------------------------
# Signup
# ---------------------------------------------------------------------------

def test_customer_signup_creates_a_signed_in_account(client, db_path):
    response = _signup(client)
    assert response.status_code == 201
    body = response.get_json()
    assert set(body) == {"account", "profile"}
    assert body["account"] == {
        "id": body["account"]["id"], "role": "customer", "phone_verified": False,
        "created_at": body["account"]["created_at"],
    }
    assert body["profile"] == {"id": body["profile"]["id"], "name": "Asha", "zone_id": "jayanagar"}
    token = _issued_token(response)
    with db.transaction(db_path) as conn:
        account = db.get_account(conn, body["account"]["id"])
        assert account["login_phone"] == "9800000000" and account["customer_id"] == body["profile"]["id"]
        assert db.get_customer(conn, body["profile"]["id"])["phone"] == "9800000000"
    [session] = _sessions(db_path)
    assert session["token_sha256"] == auth.hash_session_token(token) and session["account_id"] == account["id"]
    assert client.get(f"{AUTH}/me").get_json() == body


def test_worker_signup_creates_an_unverified_worker(client, db_path):
    response = _signup(client, WORKER)
    assert response.status_code == 201
    body = response.get_json()
    assert body["account"]["role"] == "worker"
    assert body["profile"] == {
        "id": body["profile"]["id"], "name": "Ravi", "zone_id": "jayanagar", "category_id": "plumbing",
        "availability": "available", "verification_status": "unverified",
    }
    with db.transaction(db_path) as conn:
        worker = db.get_worker(conn, body["profile"]["id"])
        assert worker["skills"] == ["plumbing_leak_repair"] and worker["phone"] == "9811111111"
        assert db.get_account_for_profile(conn, "worker", worker["id"])["id"] == body["account"]["id"]


@pytest.mark.parametrize(("first", "second"), [
    (CUSTOMER, {"phone": "9800000000"}),
    (CUSTOMER, {"phone": "98000-00000"}),
    (CUSTOMER, {**WORKER, "phone": "98000 00000"}),   # the other role
    (WORKER, {**CUSTOMER, "phone": "9811111111"}),
])
def test_a_registered_phone_is_a_conflict_without_a_cookie(client, db_path, first, second):
    assert _signup(client, first).status_code == 201
    client.delete_cookie(COOKIE)
    before = _counts(db_path)
    response = _signup(client, {**first, **second} if second.get("role") is None else second)
    assert response.status_code == 409
    assert response.get_json() == {
        "error": "phone_already_registered", "message": "this phone number is already registered",
    }
    assert _session_cookies(response) == [] and _counts(db_path) == before


@pytest.mark.parametrize(("change", "error"), [
    ({"role": None}, "invalid_field"),
    ({"role": "admin"}, "invalid_field"),
    ({"role": "Customer"}, "invalid_field"),
    ({"password": "short"}, "invalid_field"),
    ({"password": "p" * 129}, "invalid_field"),
    ({"password": 123456789012}, "invalid_field"),
    ({"phone": "12345"}, "invalid_field"),
    ({"phone": "９８００００００００"}, "invalid_field"),
    ({"name": ""}, "invalid_field"),
    ({"name": "a" * 101}, "invalid_field"),
    ({"zone_id": "atlantis"}, "invalid_field"),
    ({"bio": "workers only"}, "unknown_field"),
    ({"is_admin": True}, "unknown_field"),
    *[({field: "x"}, "read_only_field") for field in routes.SIGNUP_READ_ONLY],
])
def test_invalid_signups_write_nothing_and_set_no_cookie(client, db_path, change, error):
    response = _signup(client, {**CUSTOMER, **change})
    assert response.status_code == 400
    assert response.get_json()["error"] == error
    text = response.get_data(as_text=True)
    assert PASSWORD not in text and "pbkdf2" not in text and "SELECT" not in text
    assert _session_cookies(response) == []
    if db_path.exists():
        assert _counts(db_path) == {table: 0 for table in TABLES}


@pytest.mark.parametrize("missing", ["role", "phone", "password", "name", "zone_id"])
def test_missing_signup_fields(client, missing):
    body = {key: value for key, value in CUSTOMER.items() if key != missing}
    response = _signup(client, body) if missing != "role" else _post(client, f"{AUTH}/signup", body)
    assert response.status_code == 400 and response.get_json()["error"] == "missing_fields"


@pytest.mark.parametrize("worker_change", [
    {"price": 0}, {"service_radius_km": 51}, {"skills": ["not_a_skill"]}, {"category_id": "astrology"},
    {"verification_status": "verified"},
])
def test_invalid_worker_signups_are_refused(client, db_path, worker_change):
    response = _signup(client, {**WORKER, **worker_change})
    assert response.status_code == 400 and _session_cookies(response) == []
    if db_path.exists():
        assert _counts(db_path)["worker"] == 0


@pytest.mark.parametrize("data", ["{not json", "[1, 2]", '"a string"', "null"])
def test_malformed_signup_body(client, data):
    response = client.post(f"{AUTH}/signup", data=data, content_type="application/json", headers=BROWSER)
    assert response.status_code == 400 and response.get_json()["error"] == "malformed_request"


def test_invalid_input_is_refused_before_any_hashing(client, monkeypatch):
    monkeypatch.setattr(auth, "generate_password_hash", lambda *a, **k: pytest.fail("hashed before validating"))
    for change in ({"zone_id": "atlantis"}, {"phone": "12345"}, {"name": ""}, {"bio": "x"}):
        assert _signup(client, {**CUSTOMER, **change}).status_code == 400
    assert _signup(client, {**WORKER, "price": 0}).status_code == 400


def test_the_password_is_hashed_before_the_write_lock_is_taken(client, db_path, monkeypatch):
    real_generate = auth.generate_password_hash
    probes = []

    def generate_while_probing(password, method):
        db.init_db(db_path)
        probe = sqlite3.connect(db_path, timeout=0)
        try:
            probe.execute("BEGIN IMMEDIATE")  # raises "database is locked" if signup held the write lock
            probe.rollback()
            probes.append("unlocked")
        finally:
            probe.close()
        return real_generate(password, method=method)

    monkeypatch.setattr(auth, "generate_password_hash", generate_while_probing)
    assert _signup(client).status_code == 201
    assert probes == ["unlocked"]


def test_a_failed_session_creation_rolls_back_the_whole_signup(client, db_path, monkeypatch):
    def broken(conn, account_id, *, now, replacing_token=None):
        raise sqlite3.OperationalError("disk I/O error: INSERT INTO auth_session")

    monkeypatch.setattr(auth, "create_authenticated_session", broken)
    response = _signup(client, WORKER)
    assert response.status_code == 500
    assert response.get_json() == {"error": "internal_error", "message": "an unexpected server error occurred"}
    assert "INSERT" not in response.get_data(as_text=True) and PASSWORD not in response.get_data(as_text=True)
    assert _session_cookies(response) == []
    assert response.headers["Cache-Control"] == "no-store"
    assert _counts(db_path) == {table: 0 for table in TABLES}


def test_a_late_phone_conflict_rolls_back_the_new_profile(client, db_path, monkeypatch):
    assert _signup(client).status_code == 201
    client.delete_cookie(COOKIE)
    before = _counts(db_path)
    # As if another signup committed the phone after the registration check.
    monkeypatch.setattr(db, "get_account_by_login_phone", lambda conn, phone: None)
    response = _signup(client, {**WORKER, "phone": CUSTOMER["phone"]})
    assert response.status_code == 409 and _session_cookies(response) == []
    assert _counts(db_path) == before


def test_signup_while_signed_in_rotates_the_old_session(client, db_path):
    old = _issued_token(_signup(client))
    new = _issued_token(_signup(client, WORKER))
    assert new != old
    assert _as(client, old).get(f"{AUTH}/me").status_code == 401
    assert _as(client, new).get(f"{AUTH}/me").get_json()["account"]["role"] == "worker"


# ---------------------------------------------------------------------------
# Login
# ---------------------------------------------------------------------------

@pytest.fixture
def customer(client):
    response = _signup(client)
    assert response.status_code == 201
    client.delete_cookie(COOKIE)
    return response.get_json()


def test_login_signs_in_with_any_formatting_of_the_phone(client, db_path, customer):
    for phone in ("98000 00000", "9800000000", " 98000-00000 "):
        response = _login(client, phone=phone)
        assert response.status_code == 200
        assert response.get_json() == customer
        token = _issued_token(response)
        assert client.get(f"{AUTH}/me").get_json() == customer
        assert any(s["token_sha256"] == auth.hash_session_token(token) for s in _sessions(db_path))


def _failed_login_cases(client, db_path, monkeypatch):
    disabled = _signup(client, {**CUSTOMER, "phone": "9822222222"}).get_json()
    client.delete_cookie(COOKIE)
    with db.transaction(db_path) as conn:
        db.disable_account(conn, disabled["account"]["id"], now=NOW)
    return {
        "wrong password": dict(phone=CUSTOMER["phone"], password=PASSWORD + "!"),
        "unknown phone": dict(phone="9833333333"),
        "disabled account": dict(phone="9822222222"),
        "malformed phone": dict(phone="not a phone"),
        "non-string password": dict(password=["x"]),
        "over-long password": dict(password="p" * 500),
    }


def test_every_failed_login_looks_the_same_and_signs_no_one_in(client, db_path, customer, monkeypatch):
    cases = _failed_login_cases(client, db_path, monkeypatch)
    before = _sessions(db_path)
    answers = set()
    for label, kwargs in cases.items():
        response = _login(client, **kwargs)
        assert response.status_code == 401, label
        assert _session_cookies(response) == [], label
        assert response.headers["Cache-Control"] == "no-store"
        answers.add(response.get_data(as_text=True))
    assert len(answers) == 1
    assert json.loads(answers.pop()) == {
        "error": "invalid_credentials", "message": "the phone number or password is incorrect",
    }
    assert _sessions(db_path) == before


def test_unknown_phones_cost_a_dummy_verification_and_known_ones_a_real_one(client, db_path, customer, monkeypatch):
    # Every attempt does exactly one real hash check: against the dummy hash
    # for an unknown phone, against the account's own hash otherwise.
    _failed_login_cases(client, db_path, monkeypatch)
    with db.transaction(db_path) as conn:
        hashes = {
            phone: db.get_account_by_login_phone(conn, phone)["password_hash"] for phone in ("9800000000", "9822222222")
        }
    checked = []
    real_check = auth.check_password_hash
    monkeypatch.setattr(auth, "check_password_hash", lambda h, p: checked.append(h) or real_check(h, p))
    _login(client, phone="9833333333")
    _login(client, phone=CUSTOMER["phone"], password="wrong password!")
    _login(client, phone="9822222222")  # disabled: the password is still checked
    assert len(checked) == 3
    assert checked[0] == auth._dummy_password_hash(auth.PASSWORD_HASH_METHOD) and checked[0] not in hashes.values()
    assert checked[1:] == [hashes["9800000000"], hashes["9822222222"]]


@pytest.mark.parametrize("corrupted", ["scrypt:abc$salt$00", "pbkdf2:nosuchhash:1$salt$00", "plaintext", ""])
def test_a_corrupted_stored_hash_is_a_failed_login_not_a_500(client, db_path, customer, corrupted):
    with db.transaction(db_path) as conn:
        conn.execute("UPDATE account SET password_hash = ? WHERE id = ?", (corrupted, customer["account"]["id"]))
    response = _login(client)
    assert response.status_code == 401 and response.get_json()["error"] == "invalid_credentials"


def test_a_failed_session_insert_sets_no_cookie_and_keeps_no_session(client, db_path, customer, monkeypatch):
    before = _sessions(db_path)

    def broken(conn, account_id, *, now, replacing_token=None):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(auth, "create_authenticated_session", broken)
    response = _login(client)
    assert response.status_code == 500 and _session_cookies(response) == []
    assert _sessions(db_path) == before


def test_login_rotates_a_presented_session(client, db_path, customer):
    old = _issued_token(_login(client))
    new = _issued_token(_login(client))
    assert new != old
    revoked = {s["token_sha256"]: s["revoked_at"] for s in _sessions(db_path)}
    assert revoked[auth.hash_session_token(old)] is not None and revoked[auth.hash_session_token(new)] is None
    assert _as(client, old).get(f"{AUTH}/me").status_code == 401
    assert _as(client, new).get(f"{AUTH}/me").status_code == 200


def test_a_login_that_fails_after_the_password_check_keeps_the_presented_session(client, db_path, customer, monkeypatch):
    # The account is disabled between the password check and the session
    # insert: the answer is the generic 401, and the session the browser
    # presented (another account's) is untouched -- its revocation rolled
    # back with the failed insert.
    other = _signup(client, {**CUSTOMER, "phone": "9844444444"})
    presented = _issued_token(other)
    with db.transaction(db_path) as conn:
        stale = db.get_account_by_login_phone(conn, CUSTOMER["phone"])
        db.disable_account(conn, customer["account"]["id"], now=NOW)
    real_lookup = db.get_account_by_login_phone
    monkeypatch.setattr(db, "get_account_by_login_phone", lambda conn, phone: stale)
    response = _as(client, presented).post(
        f"{AUTH}/login", json={"phone": CUSTOMER["phone"], "password": PASSWORD}, headers=BROWSER,
    )
    assert response.status_code == 401 and response.get_json()["error"] == "invalid_credentials"
    assert _session_cookies(response) == []  # the browser keeps its cookie
    monkeypatch.setattr(db, "get_account_by_login_phone", real_lookup)
    assert _as(client, presented).get(f"{AUTH}/me").get_json()["profile"]["id"] == other.get_json()["profile"]["id"]


def test_login_purges_stale_sessions(client, db_path, clock, customer):
    stale_token = _issued_token(_login(client))
    clock.now = NOW + auth.SESSION_LIFETIME + timedelta(days=1)
    _login(client)
    hashes = [s["token_sha256"] for s in _sessions(db_path)]
    assert auth.hash_session_token(stale_token) not in hashes and len(hashes) == 1


@pytest.mark.parametrize("body", [{"phone": "9800000000"}, {"password": PASSWORD}, {}])
def test_login_needs_both_fields(client, body):
    response = _post(client, f"{AUTH}/login", body)
    assert response.status_code == 400 and response.get_json()["error"] == "missing_fields"


def test_login_refuses_extra_fields(client, customer):
    response = _post(client, f"{AUTH}/login", {"phone": "9800000000", "password": PASSWORD, "role": "worker"})
    assert response.status_code == 400 and response.get_json()["error"] == "unknown_field"


# ---------------------------------------------------------------------------
# /me and logout
# ---------------------------------------------------------------------------

def test_me_for_a_worker(client):
    signed_up = _signup(client, WORKER).get_json()
    response = client.get(f"{AUTH}/me")
    assert response.status_code == 200 and response.get_json() == signed_up
    assert response.headers["Cache-Control"] == "no-store"


def test_no_sensitive_field_or_raw_token_in_any_response(client):
    responses = [_signup(client, WORKER)]
    token = _issued_token(responses[0])
    client.delete_cookie(COOKIE)
    responses.append(_login(client, phone=WORKER["phone"]))
    token2 = _issued_token(responses[1])
    responses.append(client.get(f"{AUTH}/me"))
    for response in responses:
        assert not _keys(response.get_json()) & SECRET_KEYS
        text = response.get_data(as_text=True)
        for secret in (token, token2, auth.hash_session_token(token), PASSWORD, "pbkdf2", "9811111111"):
            assert secret not in text


def test_me_without_a_cookie_is_401_and_sets_nothing(client):
    response = client.get(f"{AUTH}/me")
    assert response.status_code == 401
    assert response.get_json() == {"error": "not_authenticated", "message": "sign in to continue"}
    assert _session_cookies(response) == []


@pytest.mark.parametrize("token", ["garbage", "x" * 42, "x" * 44, "a" * 42 + "!"])
def test_a_malformed_cookie_is_401_without_the_database_and_is_cleared(client, monkeypatch, token):
    _forbid_database(monkeypatch)
    response = _as(client, token).get(f"{AUTH}/me")
    assert response.status_code == 401 and _cleared(response)


@pytest.mark.parametrize("state", ["unknown", "expired", "idle", "revoked", "disabled"])
def test_an_invalid_session_is_401_and_its_cookie_cleared(client, db_path, clock, customer, state):
    token = _issued_token(_login(client))
    if state == "unknown":
        token = auth.generate_session_token()
    elif state == "expired":
        with db.transaction(db_path) as conn:  # active throughout, so only the absolute expiry applies
            last_seen = db._timestamp(NOW + auth.SESSION_LIFETIME - timedelta(hours=1))
            conn.execute("UPDATE auth_session SET last_seen_at = ?", (last_seen,))
        clock.now = NOW + auth.SESSION_LIFETIME
    elif state == "idle":
        clock.now = NOW + auth.SESSION_IDLE_TIMEOUT + timedelta(seconds=1)
    elif state == "revoked":
        _as(client, token).post(f"{AUTH}/logout", json={}, headers=BROWSER)
    else:
        with db.transaction(db_path) as conn:
            # A session row that escaped revocation.
            conn.execute("UPDATE account SET disabled_at = ?", (db._timestamp(NOW),))
    response = _as(client, token).get(f"{AUTH}/me")
    assert response.status_code == 401 and _cleared(response)


def test_a_database_failure_while_resolving_is_a_500_not_anonymous(client, customer, monkeypatch):
    token = _issued_token(_login(client))

    def broken(conn, token, *, now):
        raise sqlite3.OperationalError("no such table: auth_session")

    monkeypatch.setattr(auth, "resolve_session", broken)
    response = _as(client, token).get(f"{AUTH}/me")
    assert response.status_code == 500
    assert response.get_json() == {"error": "internal_error", "message": "an unexpected server error occurred"}
    assert "auth_session" not in response.get_data(as_text=True)


def test_logout_revokes_the_session_and_clears_the_cookie(client, db_path, customer):
    token = _issued_token(_login(client))
    response = _as(client, token).post(f"{AUTH}/logout", json={}, headers=BROWSER)
    assert response.status_code == 200 and response.get_json() == {"signed_out": True}
    assert _cleared(response) and response.headers["Cache-Control"] == "no-store"
    [session] = [s for s in _sessions(db_path) if s["token_sha256"] == auth.hash_session_token(token)]
    assert session["revoked_at"] == db._timestamp(NOW)
    assert _as(client, token).get(f"{AUTH}/me").status_code == 401


def test_logout_is_idempotent(client, customer):
    token = _issued_token(_login(client))
    for _ in range(3):
        response = _as(client, token).post(f"{AUTH}/logout", json={}, headers=BROWSER)
        assert response.status_code == 200 and response.get_json() == {"signed_out": True} and _cleared(response)


@pytest.mark.parametrize("cookie", [None, "garbage", "x" * 44])
def test_logout_without_a_usable_cookie_still_succeeds_and_clears_it(client, monkeypatch, cookie):
    _forbid_database(monkeypatch)  # nothing to revoke: no database access
    if cookie is not None:
        client.set_cookie(COOKIE, cookie)
    response = client.post(f"{AUTH}/logout", json={}, headers=BROWSER)
    assert response.status_code == 200 and response.get_json() == {"signed_out": True} and _cleared(response)


def test_logout_of_an_expired_session_clears_the_cookie(client, clock, customer):
    token = _issued_token(_login(client))
    clock.now = NOW + auth.SESSION_LIFETIME + timedelta(days=1)
    response = _as(client, token).post(f"{AUTH}/logout", json={}, headers=BROWSER)
    assert response.status_code == 200 and _cleared(response)


def test_a_failed_revocation_is_a_500_and_the_session_stays_live(client, db_path, customer, monkeypatch):
    token = _issued_token(_login(client))

    def broken(conn, token, *, now):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(auth, "revoke_session_token", broken)
    response = _as(client, token).post(f"{AUTH}/logout", json={}, headers=BROWSER)
    assert response.status_code == 500 and response.get_json()["error"] == "internal_error"
    assert "signed_out" not in response.get_json()
    assert response.headers["Cache-Control"] == "no-store"
    assert _cleared(response)  # the browser forgets it, but the server does not claim success
    assert all(s["revoked_at"] is None for s in _sessions(db_path))


@pytest.mark.parametrize("content_type", ["text/plain", "application/x-www-form-urlencoded"])
def test_logout_refuses_non_json_bodies(client, customer, content_type):
    token = _issued_token(_login(client))
    response = _as(client, token).post(f"{AUTH}/logout", data="x", content_type=content_type, headers=BROWSER)
    assert response.status_code == 415
    assert _session_cookies(response) == []
    assert _as(client, token).get(f"{AUTH}/me").status_code == 200


def _oversized_json() -> bytes:
    return b'{"pad": "' + b"x" * routes.MAX_REQUEST_BYTES + b'"}'


@pytest.mark.parametrize(("label", "kwargs", "status"), [
    ("cross-site", dict(json={}, headers={"Sec-Fetch-Site": "cross-site", "Origin": "http://evil.example"}), 403),
    ("same-site", dict(json={}, headers={"Sec-Fetch-Site": "same-site"}), 403),
    ("origin only", dict(json={}, headers={"Origin": "http://localhost:5173"}), 403),
    ("text/plain", dict(data="x", content_type="text/plain", headers=BROWSER), 415),
    ("form", dict(data="a=b", content_type="application/x-www-form-urlencoded", headers=BROWSER), 415),
    ("no content type", dict(data="x", headers=BROWSER), 415),
    ("oversized", dict(data=_oversized_json(), content_type="application/json", headers=BROWSER), 413),
])
def test_a_refused_logout_neither_signs_out_nor_touches_the_cookie(client, db_path, customer, label, kwargs, status):
    token = _issued_token(_login(client))
    before = _sessions(db_path)
    response = _as(client, token).post(f"{AUTH}/logout", **kwargs)
    assert response.status_code == status, label
    assert "signed_out" not in (response.get_json() or {}), label
    assert not any(h.startswith(f"{COOKIE}=") for h in response.headers.getlist("Set-Cookie")), label
    assert response.headers["Cache-Control"] == "no-store", label
    assert _sessions(db_path) == before, label  # nothing revoked
    assert _as(client, token).get(f"{AUTH}/me").status_code == 200, label


def test_every_authentication_response_is_no_store(client, customer, monkeypatch):
    responses = [
        _login(client), _login(client, password="wrong password!"), client.get(f"{AUTH}/me"),
        _signup(client), _post(client, f"{AUTH}/login", {}), client.put(f"{AUTH}/login", headers=BROWSER),
        client.post(f"{AUTH}/login", json={"phone": "x" * 20000, "password": "y"}, headers=BROWSER),
        client.post(f"{AUTH}/login", json={}, headers={"Sec-Fetch-Site": "cross-site"}),
        client.post(f"{AUTH}/logout", json={}, headers=BROWSER), client.get(f"{AUTH}/me"),
    ]
    assert [r.status_code for r in responses] == [200, 401, 200, 409, 400, 405, 413, 403, 200, 401]
    assert all(r.headers.get("Cache-Control") == "no-store" for r in responses)


# ---------------------------------------------------------------------------
# Cookie attributes
# ---------------------------------------------------------------------------

def test_the_session_cookie_over_local_http(client):
    [cookie] = _session_cookies(_signup(client))
    assert cookie["httponly"] is True and cookie["samesite"] == "Strict" and cookie["path"] == "/"
    assert cookie["max-age"] == str(14 * 24 * 60 * 60) == str(int(auth.SESSION_LIFETIME.total_seconds()))
    assert "secure" not in cookie and "domain" not in cookie


def test_the_session_cookie_over_https_is_secure(app, clock):
    https = app.test_client()
    https.environ_base["wsgi.url_scheme"] = "https"
    response = https.post(f"{AUTH}/signup", json=CUSTOMER, headers=BROWSER, base_url="https://localhost")
    [cookie] = _session_cookies(response)
    assert cookie["secure"] is True and cookie["httponly"] is True and cookie["samesite"] == "Strict"
    cleared = https.post(f"{AUTH}/logout", json={}, headers=BROWSER, base_url="https://localhost")
    [gone] = _session_cookies(cleared)
    assert gone["value"] == "" and gone["secure"] is True and gone["httponly"] is True
    assert gone["samesite"] == "Strict" and gone["path"] == "/"


def test_a_forwarded_proto_header_is_not_trusted(client):
    response = client.post(f"{AUTH}/signup", json=CUSTOMER, headers=BROWSER | {"X-Forwarded-Proto": "https"})
    [cookie] = _session_cookies(response)
    assert "secure" not in cookie


def test_the_cleared_cookie_matches_the_issued_attributes(client, customer):
    token = _issued_token(_login(client))
    [gone] = _session_cookies(_as(client, token).post(f"{AUTH}/logout", json={}, headers=BROWSER))
    assert gone["value"] == "" and gone["path"] == "/" and gone["httponly"] is True and gone["samesite"] == "Strict"
    assert "secure" not in gone and "domain" not in gone


# ---------------------------------------------------------------------------
# CSRF: Fetch Metadata on unsafe marketplace requests
# ---------------------------------------------------------------------------

REFUSED_HEADERS = [
    {"Sec-Fetch-Site": "cross-site"},
    {"Sec-Fetch-Site": "same-site"},              # every localhost port is the same site
    {"Sec-Fetch-Site": "Same-Origin"},            # exact values only
    {"Sec-Fetch-Site": " same-origin"},
    {"Sec-Fetch-Site": "same-origin, cross-site"},
    {"Sec-Fetch-Site": ""},
    {"Sec-Fetch-Site": "garbage"},
    {"Origin": "http://localhost:5173"},          # a browser without Fetch Metadata
    {"Origin": "null"},
    {"Origin": ""},
    {"Origin": "http://evil.example", "Sec-Fetch-Site": "cross-site"},
]


def _unsafe_requests(client, db_path):
    """Every kind of unsafe marketplace request, each a real write if
    allowed: (token, [(method, path, body, the session token it is sent with)]),
    the first token being the customer's."""
    signed_up = _signup(client, {**CUSTOMER, "phone": "9855555555"}).get_json()
    token = client.get_cookie(COOKIE).value
    request_body = {"customer_id": signed_up["profile"]["id"], "description": "Tap", "zone_id": "jayanagar"}
    request = client.post("/api/marketplace/service-requests", json=request_body, headers=BROWSER).get_json()
    client.delete_cookie(COOKIE)  # a signup would otherwise end the customer's session
    worker = _signup(client, {**WORKER, "phone": "9866666666"}).get_json()["profile"]
    worker_token = client.get_cookie(COOKIE).value
    # The customer's cancel goes first: signup, login and logout all end the
    # session the customer's token names (not the worker's).
    return token, [
        ("post", f"/api/marketplace/service-requests/{request['id']}/cancel", {}, token),
        ("post", f"{AUTH}/signup", {**CUSTOMER, "phone": "9877777777"}, token),
        ("post", f"{AUTH}/login", {"phone": "9855555555", "password": PASSWORD}, token),
        ("post", f"{AUTH}/logout", {}, token),
        ("post", "/api/marketplace/customers", {"name": "Bo", "phone": "9888888888", "zone_id": "jayanagar"}, token),
        ("patch", f"/api/marketplace/workers/{worker['id']}", {"availability": "unavailable"}, worker_token),
    ]


def _state(db_path) -> str:
    with db.transaction(db_path) as conn:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
        tables = [row["name"] for row in rows]
        return repr([(table, sorted(map(tuple, conn.execute(f"SELECT * FROM {table}")))) for table in tables])


@pytest.mark.parametrize("headers", REFUSED_HEADERS)
def test_cross_site_and_unverifiable_browser_writes_are_refused_without_any_change(client, db_path, headers):
    token, requests = _unsafe_requests(client, db_path)
    before = _state(db_path)
    for method, path, body, session in requests:
        response = getattr(_as(client, session), method)(path, json=body, headers=headers)
        assert response.status_code == 403, (path, headers)
        assert response.get_json() == {
            "error": "cross_origin_request", "message": "this request must come from the marketplace's own pages",
        }
        assert _session_cookies(response) == []  # refused: not even the cookie is touched, logout included
    assert _state(db_path) == before
    assert _as(client, token).get(f"{AUTH}/me").status_code == 200  # still signed in: logout was refused


@pytest.mark.parametrize("headers", [
    {"Sec-Fetch-Site": "same-origin"}, {"Sec-Fetch-Site": "same-origin", "Origin": "http://localhost:5173"},
    {"Sec-Fetch-Site": "none"}, {},
])
def test_same_origin_user_initiated_and_non_browser_writes_are_allowed(client, db_path, headers, monkeypatch):
    monkeypatch.setenv(routes.DEV_ENDPOINTS_ENV, "1")  # POST /customers is development-only
    _, requests = _unsafe_requests(client, db_path)
    statuses = [
        getattr(_as(client, session), method)(path, json=body, headers=headers).status_code
        for method, path, body, session in requests
    ]
    assert statuses == [200, 201, 200, 200, 201, 200]


def test_the_csrf_check_needs_no_database(client, monkeypatch):
    _forbid_database(monkeypatch)
    response = client.post(f"{AUTH}/logout", json={}, headers={"Sec-Fetch-Site": "cross-site"})
    assert response.status_code == 403


@pytest.mark.parametrize("path", [f"{AUTH}/me", "/api/marketplace/health"])
def test_safe_methods_are_not_affected(client, path):
    response = client.get(path, headers={"Sec-Fetch-Site": "cross-site", "Origin": "http://evil.example"})
    assert response.status_code in (200, 401) and response.get_json().get("error") != "cross_origin_request"


def test_research_routes_are_untouched(client, monkeypatch):
    import demo.app as appmod

    monkeypatch.setattr(appmod, "get_context", lambda: (_ for _ in ()).throw(appmod.DemoUnavailable("not built")))
    for headers in ({}, {"Sec-Fetch-Site": "cross-site", "Origin": "http://evil.example"}, {"Origin": "http://x"}):
        assert client.get("/health", headers=headers).status_code == 200
        assert client.get("/health", headers=headers).headers["Access-Control-Allow-Origin"] == "*"
        assert client.get("/api/world", headers=headers).status_code == 503
        posted = client.post("/api/world", headers=headers)
        assert posted.status_code >= 400 and (posted.get_json() or {}).get("error") != "cross_origin_request"


# ---------------------------------------------------------------------------
# Identity resolution: lazy, cached, fail-closed, no database unless asked
# ---------------------------------------------------------------------------

def test_health_and_the_disabled_dev_endpoint_never_open_the_database(client, db_path, monkeypatch):
    monkeypatch.delenv(routes.DEV_ENDPOINTS_ENV, raising=False)
    _forbid_database(monkeypatch)
    for token in (auth.generate_session_token(), "garbage"):
        client.set_cookie(COOKIE, token)
        assert client.get("/api/marketplace/health").status_code == 200
        assert client.get("/api/marketplace/dev/demo-workers").status_code == 404
    assert not db_path.exists()


@pytest.fixture
def probe_app(db_path, clock):
    """A separate app with test-only routes behind require_account."""
    probe = Blueprint("probe", __name__)

    @probe.get("/any")
    @routes.require_account()
    def any_account():
        first, second = routes.current_identity(), routes.current_identity()
        assert first is second
        return jsonify({"role": first.role})

    @probe.get("/worker-only")
    @routes.require_account("worker")
    def worker_only():
        return jsonify({"worker_id": routes.current_identity().worker_id})

    @probe.get("/customer-or-worker")
    @routes.require_account("customer", "worker")
    def either():
        return jsonify({"ok": True})

    app = Flask(__name__)
    app.register_blueprint(probe)
    app.config["PROPAGATE_EXCEPTIONS"] = False
    return app


def _token_for(db_path, body):
    from demo.app import app as real_app

    response = real_app.test_client().post(f"{AUTH}/signup", json=body, headers=BROWSER)
    return _issued_token(response)


def test_require_account_distinguishes_anonymous_wrong_role_and_right_role(probe_app, db_path):
    client = probe_app.test_client()
    customer_token, worker_token = _token_for(db_path, CUSTOMER), _token_for(db_path, WORKER)
    assert client.get("/any").status_code == 401
    assert client.get("/any").get_json()["error"] == "not_authenticated"
    _as(client, customer_token)
    assert client.get("/any").get_json() == {"role": "customer"}
    wrong = client.get("/worker-only")
    assert wrong.status_code == 403 and wrong.get_json()["error"] == "wrong_role"
    assert client.get("/customer-or-worker").status_code == 200
    _as(client, worker_token)
    assert client.get("/worker-only").status_code == 200


def test_identity_is_resolved_once_per_request(probe_app, db_path, monkeypatch):
    token = _token_for(db_path, CUSTOMER)
    calls = []
    real_resolve = auth.resolve_session
    monkeypatch.setattr(
        auth, "resolve_session", lambda conn, t, *, now: calls.append(1) or real_resolve(conn, t, now=now),
    )
    assert _as(probe_app.test_client(), token).get("/any").status_code == 200
    assert calls == [1]


def test_a_database_failure_is_never_anonymous_even_outside_the_marketplace(probe_app, db_path, monkeypatch):
    token = _token_for(db_path, CUSTOMER)

    def broken(conn, t, *, now):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(auth, "resolve_session", broken)
    assert _as(probe_app.test_client(), token).get("/any").status_code == 500


def test_require_account_refuses_unknown_roles_at_definition():
    with pytest.raises(Exception, match="role"):
        routes.require_account("admin")
