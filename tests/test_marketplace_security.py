"""
M5 security hardening (docs/marketplace.md, "Abuse controls" and
"Loopback, Host and logging"), against temporary marketplace databases --
never the developer's instance/marketplace.db:

- app-wide Host and loopback-client checks, before any route, body or database;
- security response headers and a per-request ID;
- safe logging of unexpected failures and security events;
- bounded password hashing, sign-in and signup attempt limits;
- durable quotas (open/daily requests, recommendation runs, live sessions)
  and process-local ones (daily worker requests, decline cooldowns);
- customer cancellation of OPEN, REQUESTED and ACCEPTED requests;
- refusing assignments to workers who cannot sign in;
- JSON nesting, scalar create fields, version-4 idempotency keys and the
  dummy verification for a corrupt stored hash.

In-memory windows read security.monotonic, which the `clock` fixture pins;
nothing here sleeps to make a window pass.
"""

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import yaml
from werkzeug.test import EnvironBuilder, run_wsgi_app

from conftest import age_recommendation_sets, distinct_loopback_address
from marketplace import auth, db, lifecycle, routes, security
from marketplace.routes import RECOMMENDER_CONFIG_KEY, install_recommender
from marketplace.validation import TAXONOMY_PATH, ZONES_PATH

API = "/api/marketplace"
AUTH = f"{API}/auth"
REQUESTS = f"{API}/service-requests"
WORKERS = f"{API}/workers"
PASSWORD = "correct horse battery"
SECRET = "do-not-log-9812345678-hunter2"


class StubRanker:
    def __init__(self):
        self.calls = 0
        self.during_score = None

    def score(self, frame):
        self.calls += 1
        if self.during_score is not None:
            self.during_score()
        return np.array([float(y) for y in frame["years_experience"]])


class Clock:
    def __init__(self):
        self.now = 1_000_000.0


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "marketplace.db"
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(path))
    return path


@pytest.fixture
def app():
    from demo.app import app as flask_app
    saved = flask_app.config.get(RECOMMENDER_CONFIG_KEY)
    yield flask_app
    if saved is None:
        flask_app.config.pop(RECOMMENDER_CONFIG_KEY, None)
    else:
        flask_app.config[RECOMMENDER_CONFIG_KEY] = saved


@pytest.fixture
def cheap_hashing(monkeypatch):
    monkeypatch.setattr(auth, "PASSWORD_HASH_METHOD", "pbkdf2:sha256:1")


@pytest.fixture
def client(app, db_path, cheap_hashing):
    return app.test_client()


@pytest.fixture
def clock(monkeypatch):
    pinned = Clock()
    monkeypatch.setattr(security, "monotonic", lambda: pinned.now)
    return pinned


@pytest.fixture
def ranker(app):
    stub = StubRanker()
    install_recommender(
        app, ranker=stub, fitted_price_state={"category_medians": {"electrical": 500.0}, "global_median": 550.0},
        detour_factor=1.3, taxonomy=yaml.safe_load(TAXONOMY_PATH.read_text()),
        zones=yaml.safe_load(ZONES_PATH.read_text()), model_version="stub-ranker/test",
    )
    return stub


@pytest.fixture
def customer(client, customer_accounts):
    return customer_accounts.sign_up(client)


def _phone() -> str:
    return f"9{uuid.uuid4().int % 10**9:09d}"


def _signup(client, *, phone=None, address="127.0.0.1", role="customer", **profile):
    body = {"role": role, "phone": phone or _phone(), "password": PASSWORD, "name": "Asha", "zone_id": "koramangala"}
    if role == "worker":
        body |= {"service_radius_km": 8, "category_id": "electrical", "years_experience": 5, "price": 400}
    return client.post(f"{AUTH}/signup", json=body | profile, environ_base={"REMOTE_ADDR": address})


def _login(client, phone, password=PASSWORD, *, address="127.0.0.1"):
    client.delete_cookie(routes.SESSION_COOKIE)
    return client.post(f"{AUTH}/login", json={"phone": phone, "password": password}, environ_base={"REMOTE_ADDR": address})


def _new_request(client, customer, *, key=None, **overrides):
    body = {"customer_id": customer["id"], "description": "Ceiling fan sparks", "zone_id": "koramangala",
            "category_id": "electrical"} | overrides
    headers = {"Idempotency-Key": key} if key else {}
    return client.post(REQUESTS, json=body, headers=headers)


def _created_request(client, customer, **overrides):
    response = _new_request(client, customer, **overrides)
    assert response.status_code == 201, response.get_json()
    return response.get_json()


def _error(response, status, error):
    assert response.status_code == status, response.get_json()
    body = response.get_json()
    assert body["error"] == error and body["message"]
    return body


def _count(db_path, table, where="1", params=()):
    with db.transaction(db_path) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {where}", params).fetchone()[0]


def _stored_request(db_path, request_id):
    with db.transaction(db_path) as conn:
        return db.get_service_request(conn, request_id)


def _forbid(monkeypatch, *targets):
    for module, name in targets:
        monkeypatch.setattr(module, name, lambda *a, _n=name, **k: pytest.fail(f"{_n} was called"))


# ===========================================================================
# B. Host and loopback
# ===========================================================================

@pytest.mark.parametrize("host", [
    "localhost", "localhost:8000", "LOCALHOST:5173", "LocalHost", "127.0.0.1", "127.0.0.1:8000", "[::1]",
    "[::1]:8000", "localhost:65535", "localhost:1",
])
@pytest.mark.parametrize("path", ["/health", f"{API}/health"])
def test_loopback_host_headers_are_accepted(client, host, path):
    response = client.get(path, environ_overrides={"HTTP_HOST": host})
    assert response.status_code == 200, (host, response.get_json())


@pytest.mark.parametrize("host", [
    "evil.example", "evil.example:8000", "localhost.evil.example", "localhost.", "localhost.:8000", "127.0.0.2",
    "127.0.0.1.nip.io", "::1", "[::1", "[::2]", "[0:0:0:0:0:0:0:1]", "localhost:0", "localhost:08000",
    "localhost:65536", "localhost:99999", "localhost:", "localhost:abc", "user@localhost", "localhost:8000 ",
    " localhost", "", "localhost,evil.example", "0.0.0.0", "2130706433",
])
def test_other_host_headers_are_refused(app, db_path, host):
    # Straight to the WSGI app: the test client itself cannot build URLs for
    # some of these (e.g. an out-of-range port).
    status, body = _raw(app, f"{API}/health", host=host)
    assert (status, body["error"]) == (400, "invalid_host"), host


def test_a_request_without_any_host_header_is_refused(app, db_path):
    status, body = _raw(app, "/health", host=None)
    assert (status, body["error"]) == (400, "invalid_host")


def _raw(app, path, *, host):
    """(status code, JSON body) for a GET with exactly this Host header
    (None: none at all)."""
    environ = EnvironBuilder(path=path).get_environ() | {"REMOTE_ADDR": "127.0.0.1"}
    if host is None:
        del environ["HTTP_HOST"]
    else:
        environ["HTTP_HOST"] = host
    app_iter, status, _headers = run_wsgi_app(app.wsgi_app, environ, buffered=True)
    return int(status.split()[0]), json.loads(b"".join(app_iter))


@pytest.mark.parametrize("address", ["127.0.0.1", "127.8.9.10", "127.255.255.254", "::1", "::ffff:127.0.0.1"])
def test_loopback_clients_are_accepted(client, address):
    assert client.get(f"{API}/health", environ_base={"REMOTE_ADDR": address}).status_code == 200


@pytest.mark.parametrize("address", [
    "10.0.0.5", "192.168.1.20", "172.16.0.1", "8.8.8.8", "0.0.0.0", "::", "2001:db8::1", "fe80::1",
    "::ffff:10.0.0.1", "not-an-address", "",
])
def test_non_loopback_clients_are_refused(client, address):
    response = client.get(f"{API}/health", environ_base={"REMOTE_ADDR": address})
    assert (response.status_code, response.get_json()["error"]) == (403, "loopback_only"), address


def test_forwarded_headers_are_never_trusted(client):
    forged = {"X-Forwarded-For": "127.0.0.1", "X-Real-IP": "127.0.0.1", "Forwarded": "for=127.0.0.1;host=localhost",
              "X-Forwarded-Host": "localhost"}
    remote = client.get(f"{API}/health", headers=forged, environ_base={"REMOTE_ADDR": "10.0.0.5"})
    assert (remote.status_code, remote.get_json()["error"]) == (403, "loopback_only")
    rebound = client.get(f"{API}/health", headers=forged, environ_overrides={"HTTP_HOST": "evil.example"})
    assert (rebound.status_code, rebound.get_json()["error"]) == (400, "invalid_host")


@pytest.mark.parametrize("environ", [
    {"environ_overrides": {"HTTP_HOST": "rebound.example:8000"}},
    {"environ_base": {"REMOTE_ADDR": "192.168.1.20"}},
], ids=["dns-rebinding-host", "remote-client"])
def test_refusals_come_before_any_route_body_or_database(client, monkeypatch, db_path, environ):
    """A rebinding page passes the CSRF check (its requests are
    same-origin), so the Host check must stop it first: no route runs, no
    body is read, no database is opened, no research context is built."""
    import demo.app as demo

    _forbid(monkeypatch, (db, "init_db"), (db, "connect"), (routes, "_json_object"), (demo, "get_context"),
            (auth, "hash_password"), (auth, "verify_dummy_password"))
    browser = {"Sec-Fetch-Site": "same-origin", "Origin": "http://rebound.example:8000"}
    responses = [
        client.post(f"{AUTH}/signup", json={"role": "customer"}, headers=browser, **environ),
        client.post(f"{AUTH}/login", json={"phone": "9800000000", "password": PASSWORD}, headers=browser, **environ),
        client.get(f"{API}/dev/demo-workers", **environ),
        client.get("/api/world", **environ),
        client.get("/no-such-route", **environ),
    ]
    assert {r.status_code for r in responses} == {400 if "environ_overrides" in environ else 403}
    assert not db_path.exists()


def test_host_check_helpers():
    assert security.is_allowed_host("[::1]:5173") and security.is_allowed_host("127.0.0.1:65535")
    assert not security.is_allowed_host(None) and not security.is_allowed_host(b"localhost")
    assert security.is_loopback_address("::ffff:127.0.0.1") and not security.is_loopback_address(None)


# ===========================================================================
# I. Security headers and request IDs
# ===========================================================================

def _assert_security_headers(response):
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Referrer-Policy"] == "no-referrer"
    assert response.headers["Content-Security-Policy"] == "default-src 'none'; frame-ancestors 'none'"
    assert len(response.headers["X-Request-ID"]) == 32
    assert "Strict-Transport-Security" not in response.headers  # no HTTPS yet


def test_security_headers_on_every_kind_of_response(client, customer):
    responses = [
        client.get(f"{API}/health"),
        client.get(f"{API}/customers/{customer['id']}"),                        # private 200
        client.get(f"{REQUESTS}/{uuid.uuid4()}"),                               # 404
        client.post(f"{AUTH}/login", json={"phone": "x"}),                      # 400
        client.post(f"{AUTH}/logout", json={}, headers={"Sec-Fetch-Site": "cross-site"}),  # CSRF 403
        client.get("/health"),                                                  # research
        client.get("/no-such-route"),                                           # app 404
        client.get("/health", environ_overrides={"HTTP_HOST": "evil.example"}),  # refused before routing
        client.get("/health", environ_base={"REMOTE_ADDR": "10.0.0.5"}),
    ]
    for response in responses:
        _assert_security_headers(response)
    assert len({r.headers["X-Request-ID"] for r in responses}) == len(responses)


def test_cors_is_unchanged(client):
    assert client.get("/health").headers["Access-Control-Allow-Origin"] == "*"
    assert "Access-Control-Allow-Origin" not in client.get(f"{API}/health").headers


# ===========================================================================
# D. Safe logging
# ===========================================================================

def _logged(caplog, logger):
    records = [r for r in caplog.records if r.name == logger]
    return [(json.loads(r.getMessage().split(" ", 1)[1].split("\n", 1)[0]), r.getMessage()) for r in records]


def _raise_secret(*_args, **_kwargs):
    raise RuntimeError(SECRET)


def test_an_unexpected_marketplace_failure_is_logged_once_without_details(client, customer, caplog, monkeypatch):
    request = _created_request(client, customer)
    monkeypatch.setattr(db, "get_service_request_for_customer", _raise_secret)
    with caplog.at_level("INFO"):
        response = client.get(f"{REQUESTS}/{request['id']}")
    assert (response.status_code, response.get_json()["error"]) == (500, "internal_error")
    assert SECRET not in json.dumps(response.get_json())
    [(record, text)] = _logged(caplog, "marketplace.errors")
    assert record == {
        "category": "unexpected_exception", "event": "unexpected_exception", "exception": "RuntimeError",
        "request_id": response.headers["X-Request-ID"], "method": "GET",
        "endpoint": "marketplace.get_service_request", "route": f"{REQUESTS}/<request_id>",
    }
    assert "_raise_secret" in text  # the stack frames, so it can be found
    assert SECRET not in caplog.text and request["id"] not in caplog.text
    assert text.count("Traceback") == 0 and len([r for r in caplog.records if r.exc_info]) == 0


def test_a_database_failure_is_logged_once_and_still_a_500(client, customer, caplog, monkeypatch):
    def locked(*_args, **_kwargs):
        raise sqlite3.OperationalError(SECRET)

    monkeypatch.setattr(db, "list_service_requests_for_customer", locked)
    with caplog.at_level("INFO"):
        response = client.get(f"{API}/customers/{customer['id']}/service-requests")
    assert (response.status_code, response.get_json()["error"]) == (500, "internal_error")
    [(record, _)] = _logged(caplog, "marketplace.errors")
    assert (record["category"], record["exception"]) == ("database_error", "OperationalError")
    assert SECRET not in caplog.text


def test_a_session_lookup_failure_is_never_anonymous_and_is_logged(client, customer, caplog, monkeypatch):
    def broken(*_args, **_kwargs):
        raise sqlite3.OperationalError(SECRET)

    monkeypatch.setattr(db, "get_session_with_account", broken)
    with caplog.at_level("INFO"):
        response = client.get(f"{AUTH}/me")
    assert response.status_code == 500
    [(record, _)] = _logged(caplog, "marketplace.errors")
    assert record["category"] == "database_error"


def test_an_unexpected_research_failure_is_logged_by_the_app_catch_all(client, caplog, monkeypatch):
    import demo.app as demo

    monkeypatch.setattr(demo, "get_context", _raise_secret)
    with caplog.at_level("INFO"):
        response = client.get("/api/world")
    assert (response.status_code, response.get_json()["error"]) == (500, "internal_error")
    [(record, _)] = _logged(caplog, "marketplace.errors")
    assert (record["exception"], record["endpoint"]) == ("RuntimeError", "get_world")
    assert SECRET not in caplog.text


def test_security_events_never_carry_credentials_phones_or_tokens(client, caplog):
    phone = _phone()
    assert _signup(client, phone=phone).status_code == 201
    token = client.get_cookie(routes.SESSION_COOKIE).value
    with caplog.at_level("INFO"):
        _login(client, phone, "wrong password!!")
        client.set_cookie(routes.SESSION_COOKIE, token)
        client.post(f"{AUTH}/logout", json={}, headers={"Sec-Fetch-Site": "cross-site"})
        client.get(f"{API}/health", environ_overrides={"HTTP_HOST": "evil.example"})
        client.get(f"{API}/health", environ_base={"REMOTE_ADDR": "10.0.0.5"})
    events = [record["event"] for record, _ in _logged(caplog, "marketplace.security")]
    assert events == ["login_failed", "cross_origin_request_refused", "invalid_host_refused", "non_loopback_client_refused"]
    for secret in (phone, PASSWORD, "wrong password!!", token, auth.hash_session_token(token), "evil.example", "10.0.0.5"):
        assert secret not in caplog.text


def test_security_events_accept_only_fixed_fields():
    with pytest.raises(ValueError):
        security.log_security_event("login_failed", phone="9800000000")


# ===========================================================================
# E. Password hashing capacity
# ===========================================================================

def test_hash_concurrency_is_at_most_four():
    import os
    assert security.HASH_CONCURRENCY == min(4, os.cpu_count() or 1)


@pytest.fixture
def all_hash_slots_busy(monkeypatch):
    monkeypatch.setattr(security, "HASH_SLOT_WAIT_SECONDS", 0.01)
    slots = security.STATE.hash_slots
    for _ in range(security.HASH_CONCURRENCY):
        assert slots.acquire(blocking=False)
    yield
    for _ in range(security.HASH_CONCURRENCY):
        slots.release()


def test_no_free_hashing_slot_is_a_503_without_hashing(client, db_path, all_hash_slots_busy, monkeypatch, caplog):
    phone = _phone()
    with monkeypatch.context() as patch:
        _forbid(patch, (auth, "hash_password"), (auth, "verify_password"), (auth, "verify_dummy_password"))
        with caplog.at_level("INFO"):
            responses = [_signup(client, phone=phone), _login(client, phone), _login(client, _phone())]
    for response in responses:
        assert (response.status_code, response.get_json()["error"]) == (503, "server_busy")
        assert response.headers["Retry-After"] == "1"
    assert [r["event"] for r, _ in _logged(caplog, "marketplace.security")] == ["password_hash_capacity_exhausted"] * 3
    assert _count(db_path, "account") == 0


def test_a_503_is_not_a_failed_login(client, monkeypatch):
    phone = _phone()
    with monkeypatch.context() as patch:
        patch.setattr(security, "HASH_SLOT_WAIT_SECONDS", 0.01)
        slots = security.STATE.hash_slots
        for _ in range(security.HASH_CONCURRENCY):
            slots.acquire(blocking=False)
        for _ in range(security.LOGIN_FAILURES_PER_PHONE_AND_IP + 2):
            assert _login(client, phone).status_code == 503
        for _ in range(security.HASH_CONCURRENCY):
            slots.release()
    statuses = [_login(client, phone, "wrong password!!").status_code for _ in range(6)]
    assert statuses == [401] * 5 + [429]


def test_hashing_slots_are_released_on_success_and_on_errors(client, monkeypatch):
    phone = _phone()
    assert _signup(client, phone=phone).status_code == 201
    assert _login(client, phone).status_code == 200
    assert _login(client, phone, "wrong password!!").status_code == 401
    with monkeypatch.context() as patch:
        patch.setattr(auth, "verify_password", _raise_secret)
        assert _login(client, phone).status_code == 500
    slots = security.STATE.hash_slots
    acquired = [slots.acquire(blocking=False) for _ in range(security.HASH_CONCURRENCY)]
    assert all(acquired)  # every slot is free again
    for _ in acquired:
        slots.release()


# ===========================================================================
# E. Sign-in limits
# ===========================================================================

@pytest.fixture
def account_phone(client):
    phone = _phone()
    assert _signup(client, phone=phone, address=distinct_loopback_address()).status_code == 201
    client.delete_cookie(routes.SESSION_COOKIE)
    return phone


def _counting_hashes(monkeypatch):
    calls = []
    real_verify, real_dummy = auth.verify_password, auth.verify_dummy_password
    monkeypatch.setattr(auth, "verify_password", lambda *a: calls.append("verify") or real_verify(*a))
    monkeypatch.setattr(auth, "verify_dummy_password", lambda *a: calls.append("dummy") or real_dummy(*a))
    return calls


def test_five_failures_per_phone_and_address_then_429(client, account_phone, clock, monkeypatch):
    hashes = _counting_hashes(monkeypatch)
    for _ in range(security.LOGIN_FAILURES_PER_PHONE_AND_IP):
        _error(_login(client, account_phone, "wrong password!!", address="127.0.0.9"), 401, "invalid_credentials")
    assert len(hashes) == 5
    refused = _login(client, account_phone, address="127.0.0.9")  # even the right password
    _error(refused, 429, "too_many_attempts")
    assert refused.headers["Retry-After"] == str(security.LOGIN_FAILURE_WINDOW_SECONDS)
    assert refused.headers["Cache-Control"] == "no-store"
    assert len(hashes) == 5  # refused before any lookup or hashing
    assert routes.SESSION_COOKIE not in refused.headers.get("Set-Cookie", "")
    # The same phone from another address, and another phone from this one, are unaffected.
    assert _login(client, account_phone, address="127.0.0.10").status_code == 200
    assert _login(client, _phone(), address="127.0.0.9").status_code == 401
    # Never a permanent lockout: the window passes.
    clock.now += security.LOGIN_FAILURE_WINDOW_SECONDS
    assert _login(client, account_phone, address="127.0.0.9").status_code == 200


def test_the_limit_reads_the_same_for_registered_and_unknown_phones(client, account_phone):
    unknown = _phone()
    for phone in (account_phone, unknown):
        for _ in range(security.LOGIN_FAILURES_PER_PHONE_AND_IP):
            _login(client, phone, "wrong password!!", address="127.0.0.9")
    registered, unregistered = (_login(client, p, address="127.0.0.9") for p in (account_phone, unknown))
    assert registered.get_json() == unregistered.get_json()
    assert registered.headers["Retry-After"] == unregistered.headers["Retry-After"]


def test_the_phone_is_normalized_for_the_limit(client, account_phone):
    spaced = f"{account_phone[:5]} {account_phone[5:]}"
    for phone in (account_phone, spaced, f" {account_phone}", spaced, account_phone):
        assert _login(client, phone, "wrong password!!", address="127.0.0.9").status_code == 401
    assert _login(client, spaced, address="127.0.0.9").status_code == 429


def test_a_successful_sign_in_clears_that_pairs_failures(client, account_phone):
    for _ in range(4):
        assert _login(client, account_phone, "wrong password!!", address="127.0.0.9").status_code == 401
    assert _login(client, account_phone, address="127.0.0.9").status_code == 200
    statuses = [_login(client, account_phone, "wrong password!!", address="127.0.0.9").status_code for _ in range(6)]
    assert statuses == [401] * 5 + [429]


def test_twenty_failures_per_address_across_phones_then_429(client, account_phone, clock):
    for _ in range(security.LOGIN_FAILURES_PER_IP):
        assert _login(client, _phone(), "wrong password!!", address="127.0.0.9").status_code == 401
    _error(_login(client, account_phone, address="127.0.0.9"), 429, "too_many_attempts")
    _error(_login(client, _phone(), address="127.0.0.9"), 429, "too_many_attempts")
    assert _login(client, account_phone, address="127.0.0.10").status_code == 200
    clock.now += security.LOGIN_FAILURE_WINDOW_SECONDS
    assert _login(client, account_phone, address="127.0.0.9").status_code == 200


def test_malformed_sign_ins_are_not_counted(client, account_phone):
    for _ in range(security.LOGIN_FAILURES_PER_IP + 1):
        assert client.post(f"{AUTH}/login", json={"phone": account_phone}).status_code == 400
    assert _login(client, account_phone).status_code == 200


def test_a_corrupt_stored_hash_costs_the_dummy_verification(client, account_phone, db_path, monkeypatch):
    with db.transaction(db_path) as conn:
        conn.execute("UPDATE account SET password_hash = 'plaintext password' WHERE login_phone = ?", (account_phone,))
    hashes = _counting_hashes(monkeypatch)
    computed = []
    real_check = auth.check_password_hash
    monkeypatch.setattr(auth, "check_password_hash", lambda stored, pw: computed.append(stored) or real_check(stored, pw))
    _error(_login(client, account_phone), 401, "invalid_credentials")
    assert hashes[0] == "dummy"  # (the dummy verification itself goes through verify_password)
    assert computed == [auth._dummy_password_hash(auth.PASSWORD_HASH_METHOD)]  # one real hash, never the corrupt value


# ===========================================================================
# E. Signup limits and the phone pre-check
# ===========================================================================

def test_five_signups_per_address_per_hour(client, db_path, clock, monkeypatch):
    for _ in range(security.SIGNUPS_PER_IP):
        assert _signup(client, address="127.0.0.9").status_code == 201
    accounts = _count(db_path, "account")
    with monkeypatch.context() as patch:
        _forbid(patch, (auth, "hash_password"))
        refused = _signup(client, address="127.0.0.9")
    _error(refused, 429, "too_many_attempts")
    assert refused.headers["Retry-After"] == str(security.SIGNUP_WINDOW_SECONDS)
    assert _count(db_path, "account") == accounts
    assert _signup(client, address="127.0.0.10").status_code == 201
    clock.now += security.SIGNUP_WINDOW_SECONDS
    assert _signup(client, address="127.0.0.9").status_code == 201


def test_every_signup_attempt_counts_including_refused_ones(client):
    for _ in range(security.SIGNUPS_PER_IP):
        assert _signup(client, address="127.0.0.9", password="short").status_code == 400
    _error(_signup(client, address="127.0.0.9"), 429, "too_many_attempts")


def test_a_registered_phone_is_refused_before_hashing(client, db_path, monkeypatch):
    phone = _phone()
    assert _signup(client, phone=phone).status_code == 201
    profiles = _count(db_path, "customer")
    with monkeypatch.context() as patch:
        _forbid(patch, (auth, "hash_password"))
        _error(_signup(client, phone=f"{phone[:5]}-{phone[5:]}", address="127.0.0.9"), 409, "phone_already_registered")
    assert _count(db_path, "customer") == profiles


def test_a_phone_registered_during_hashing_is_still_a_conflict(client, db_path, monkeypatch):
    phone = _phone()
    real = auth.hash_password

    def racing(password):
        hashed = real(password)
        with db.transaction(db_path, immediate=True) as conn:  # a concurrent signup wins the phone
            db.create_account_with_profile(
                conn, role="worker", phone=phone, password_hash=hashed,
                profile={"name": "Other", "zone_id": "koramangala", "service_radius_km": 8,
                         "category_id": "electrical", "years_experience": 5, "price": 400},
            )
        return hashed

    monkeypatch.setattr(auth, "hash_password", racing)
    _error(_signup(client, phone=phone), 409, "phone_already_registered")
    assert (_count(db_path, "account"), _count(db_path, "customer"), _count(db_path, "auth_session")) == (1, 0, 0)


# ===========================================================================
# F. Live sessions
# ===========================================================================

def test_an_account_keeps_at_most_ten_live_sessions(client, account_phone, db_path):
    tokens = []
    for _ in range(auth.MAX_LIVE_SESSIONS + 2):
        assert _login(client, account_phone).status_code == 200
        tokens.append(client.get_cookie(routes.SESSION_COOKIE).value)
    live = _count(db_path, "auth_session", "revoked_at IS NULL")
    assert live == auth.MAX_LIVE_SESSIONS
    statuses = []
    for token in tokens:
        client.set_cookie(routes.SESSION_COOKIE, token)
        statuses.append(client.get(f"{AUTH}/me").status_code)
    assert statuses == [401, 401] + [200] * auth.MAX_LIVE_SESSIONS  # the two oldest were revoked


def test_the_newest_session_survives_even_with_equal_timestamps(db_path):
    db.init_db(db_path)
    now = datetime(2026, 10, 12, 12, tzinfo=timezone.utc)
    with db.transaction(db_path, immediate=True) as conn:
        account = db.create_account_with_profile(
            conn, role="customer", phone="9800000000", password_hash="pbkdf2:sha256:1$salt$" + "0" * 64,
            profile={"name": "Asha", "zone_id": "koramangala"},
        )["account"]
        issued = [auth.create_authenticated_session(conn, account["id"], now=now) for _ in range(12)]
        resolved = [auth.resolve_session(conn, s.token, now=now) is not None for s in issued]
    assert resolved == [False, False] + [True] * 10


def test_stale_sessions_do_not_count_against_the_cap(db_path):
    db.init_db(db_path)
    now = datetime(2026, 10, 12, 12, tzinfo=timezone.utc)
    with db.transaction(db_path, immediate=True) as conn:
        account = db.create_account_with_profile(
            conn, role="customer", phone="9800000000", password_hash="pbkdf2:sha256:1$salt$" + "0" * 64,
            profile={"name": "Asha", "zone_id": "koramangala"},
        )["account"]
        for _ in range(10):  # all idle by `later`
            auth.create_authenticated_session(conn, account["id"], now=now)
        later = now + auth.SESSION_IDLE_TIMEOUT + timedelta(seconds=1)
        fresh = auth.create_authenticated_session(conn, account["id"], now=later)
        revoked = conn.execute("SELECT COUNT(*) FROM auth_session WHERE revoked_at IS NOT NULL").fetchone()[0]
        assert revoked == 0 and auth.resolve_session(conn, fresh.token, now=later) is not None


# ===========================================================================
# F. Service-request quotas (durable)
# ===========================================================================

def test_at_most_ten_open_requests(client, customer, db_path):
    created = [_created_request(client, customer) for _ in range(routes.MAX_OPEN_SERVICE_REQUESTS)]
    key = str(uuid.uuid4())
    for response in (_new_request(client, customer), _new_request(client, customer, key=key)):
        body = _error(response, 409, "too_many_open_requests")
        assert "Retry-After" not in response.headers and body
    assert _count(db_path, "service_request") == routes.MAX_OPEN_SERVICE_REQUESTS
    assert _count(db_path, "service_request_idempotency") == 0
    # Cancelling one makes room.
    assert client.post(f"{REQUESTS}/{created[0]['id']}/cancel").status_code == 200
    assert _new_request(client, customer, key=key).status_code == 201


def test_a_replay_is_never_refused_by_a_quota(client, customer):
    key = str(uuid.uuid4())
    first = _new_request(client, customer, key=key)
    assert first.status_code == 201
    for _ in range(routes.MAX_OPEN_SERVICE_REQUESTS - 1):
        _created_request(client, customer)
    replay = _new_request(client, customer, key=key)
    assert replay.status_code == 200 and replay.headers["Idempotent-Replayed"] == "true"
    assert replay.get_json() == first.get_json()


def _cancelled_requests(db_path, customer_id, count, created_at=None):
    with db.transaction(db_path) as conn:
        for _ in range(count):
            created = db.create_service_request(
                conn, customer_id=customer_id, description="Earlier", zone_id="koramangala",
            )
            db.cancel_service_request(conn, created["id"])
            if created_at is not None:
                conn.execute("UPDATE service_request SET created_at = ? WHERE id = ?", (created_at, created["id"]))


def test_at_most_thirty_requests_per_customer_per_day(client, customer, db_path, customer_accounts):
    _cancelled_requests(db_path, customer["id"], routes.MAX_SERVICE_REQUESTS_PER_DAY)
    refused = _new_request(client, customer)
    _error(refused, 429, "daily_request_limit")
    assert 86_000 < int(refused.headers["Retry-After"]) <= 86_400
    _error(_new_request(client, customer, key=str(uuid.uuid4())), 429, "daily_request_limit")
    assert _count(db_path, "service_request") == routes.MAX_SERVICE_REQUESTS_PER_DAY
    # Another customer is unaffected.
    other = customer_accounts.sign_up(client, "Other")
    assert _new_request(client, other).status_code == 201
    # Requests older than 24 hours no longer count.
    customer_accounts.act_as(client, customer)
    old = (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat()
    with db.transaction(db_path) as conn:
        conn.execute("UPDATE service_request SET created_at = ? WHERE customer_id = ?", (old, customer["id"]))
    assert _new_request(client, customer).status_code == 201


def test_quota_refusals_are_logged(client, customer, db_path, caplog):
    _cancelled_requests(db_path, customer["id"], routes.MAX_SERVICE_REQUESTS_PER_DAY)
    with caplog.at_level("INFO"):
        _new_request(client, customer)
    [(record, _)] = _logged(caplog, "marketplace.security")
    assert (record["event"], record["limit"], record["status"]) == ("quota_exceeded", "service_requests_per_day", 429)


# ===========================================================================
# F. Recommendation quotas (durable)
# ===========================================================================

def _pool_worker(**overrides):
    body = {"name": "Ravi", "phone": "9811111111", "zone_id": "koramangala", "service_radius_km": 8,
            "category_id": "electrical", "years_experience": 5, "price": 400} | overrides
    with db.transaction() as conn:
        return db.create_worker(conn, **body)


def test_one_recommendation_run_per_request_every_thirty_seconds(client, customer, ranker, db_path):
    _pool_worker()
    request = _created_request(client, customer)
    assert client.post(f"{REQUESTS}/{request['id']}/recommendations").status_code == 201
    calls = ranker.calls
    refused = client.post(f"{REQUESTS}/{request['id']}/recommendations")
    _error(refused, 429, "recommendation_cooldown")
    assert 1 <= int(refused.headers["Retry-After"]) <= 30
    assert ranker.calls == calls  # refused before ranking
    assert _count(db_path, "recommendation_set") == 1
    # Another request of the same customer is not held back.
    assert client.post(f"{REQUESTS}/{_created_request(client, customer)['id']}/recommendations").status_code == 201
    age_recommendation_sets(db_path, request["id"])
    assert client.post(f"{REQUESTS}/{request['id']}/recommendations").status_code == 201


def test_at_most_one_hundred_runs_per_customer_per_day(client, customer, ranker, db_path):
    earlier = _created_request(client, customer)
    now = datetime.now(timezone.utc).isoformat()
    with db.transaction(db_path) as conn:
        for _ in range(routes.MAX_RECOMMENDATIONS_PER_DAY):
            db.create_recommendation_set(
                conn, request_id=earlier["id"], model_version="m", generated_at=now, candidate_count=0,
                request_snapshot="{}", ranked=[],
            )
    request = _created_request(client, customer)
    refused = client.post(f"{REQUESTS}/{request['id']}/recommendations")
    _error(refused, 429, "daily_recommendation_limit")
    assert 86_000 < int(refused.headers["Retry-After"]) <= 86_400
    age_recommendation_sets(db_path, earlier["id"], seconds=25 * 3600)
    assert client.post(f"{REQUESTS}/{request['id']}/recommendations").status_code == 201


def test_a_run_that_lost_the_race_stores_nothing(client, customer, ranker, db_path):
    """Two runs for one request at once: the cooldown is re-checked under
    the write lock, after ranking (which never holds the lock)."""
    _pool_worker()
    request = _created_request(client, customer)

    def concurrent_run():
        ranker.during_score = None
        with db.transaction(db_path) as conn:  # would block forever if ranking held the lock
            db.create_recommendation_set(
                conn, request_id=request["id"], model_version="other", generated_at=datetime.now(timezone.utc).isoformat(),
                candidate_count=0, request_snapshot="{}", ranked=[],
            )

    ranker.during_score = concurrent_run
    _error(client.post(f"{REQUESTS}/{request['id']}/recommendations"), 429, "recommendation_cooldown")
    with db.transaction(db_path) as conn:
        assert [r[0] for r in conn.execute("SELECT model_version FROM recommendation_set")] == ["other"]


def test_a_request_cancelled_during_ranking_gets_no_set(client, customer, ranker, db_path):
    _pool_worker()
    request = _created_request(client, customer)

    def cancel():
        ranker.during_score = None
        with db.transaction(db_path) as conn:
            db.cancel_service_request(conn, request["id"])

    ranker.during_score = cancel
    _error(client.post(f"{REQUESTS}/{request['id']}/recommendations"), 409, "request_not_open")
    assert _count(db_path, "recommendation_set") == 0


# ===========================================================================
# F/G. Worker requests: who can be requested, daily count, decline cooldown
# ===========================================================================

def _account_worker(client, worker_accounts, **profile):
    return worker_accounts.sign_up(client.application.test_client(), **profile)


def _request_worker(client, request_id, worker_id):
    return client.post(f"{REQUESTS}/{request_id}/request-worker", json={"worker_id": worker_id})


def _as_worker(client, worker_accounts, worker):
    return worker_accounts.act_as(client.application.test_client(), worker)


def test_an_account_less_worker_is_recommended_but_cannot_be_requested(client, customer, ranker, db_path):
    legacy = _pool_worker()
    request = _created_request(client, customer)
    recs = client.post(f"{REQUESTS}/{request['id']}/recommendations").get_json()
    assert [w["worker"]["id"] for w in recs["workers"]] == [legacy["id"]]  # the pool is unchanged
    _error(_request_worker(client, request["id"], legacy["id"]), 409, "worker_not_requestable")
    assert _stored_request(db_path, request["id"]) == request
    with db.transaction(db_path) as conn:
        assert db.get_worker(conn, legacy["id"]) is not None  # kept


def test_a_disabled_workers_profile_is_recommended_but_cannot_be_requested(client, customer, ranker, worker_accounts, db_path):
    worker = _account_worker(client, worker_accounts)
    with db.transaction(db_path) as conn:
        db.disable_account(conn, db.get_account_for_profile(conn, "worker", worker["id"])["id"])
    request = _created_request(client, customer)
    recs = client.post(f"{REQUESTS}/{request['id']}/recommendations").get_json()
    assert [w["worker"]["id"] for w in recs["workers"]] == [worker["id"]]
    body = _error(_request_worker(client, request["id"], worker["id"]), 409, "worker_not_requestable")
    assert "disabled" not in body["message"] and "account" not in body["message"]
    assert _stored_request(db_path, request["id"])["status"] == "OPEN"


def test_earlier_checks_keep_their_precedence(client, customer, ranker):
    request = _created_request(client, customer)
    away = _pool_worker(availability="unavailable")
    _error(_request_worker(client, request["id"], away["id"]), 409, "worker_not_available")
    far = _pool_worker(category_id="plumbing")
    _error(_request_worker(client, request["id"], far["id"]), 409, "worker_not_eligible")
    _error(_request_worker(client, str(uuid.uuid4()), far["id"]), 404, "service_request_not_found")


def test_a_request_stranded_with_an_account_less_worker_can_be_cancelled(client, customer, db_path):
    legacy = _pool_worker()
    request = _created_request(client, customer)
    with db.transaction(db_path) as conn:  # assigned before M5 refused such workers
        db.transition_service_request(conn, request["id"], lifecycle.REQUESTED, worker_id=legacy["id"])
    cancelled = client.post(f"{REQUESTS}/{request['id']}/cancel")
    assert cancelled.status_code == 200 and cancelled.get_json()["status"] == "CANCELLED"


def test_at_most_twenty_worker_requests_per_customer_per_day(client, customer, ranker, worker_accounts, db_path, clock):
    worker = _account_worker(client, worker_accounts)
    legacy = _pool_worker()
    for index in range(security.WORKER_REQUESTS_PER_CUSTOMER):
        request = _created_request(client, customer)
        if index == 3:  # refused assignments are not counted
            _error(_request_worker(client, request["id"], legacy["id"]), 409, "worker_not_requestable")
        assert _request_worker(client, request["id"], worker["id"]).status_code == 200
    request = _created_request(client, customer)
    refused = _request_worker(client, request["id"], worker["id"])
    _error(refused, 429, "daily_worker_request_limit")
    assert int(refused.headers["Retry-After"]) == security.WORKER_REQUEST_WINDOW_SECONDS
    assert _stored_request(db_path, request["id"]) == request  # nothing changed
    clock.now += security.WORKER_REQUEST_WINDOW_SECONDS
    assert _request_worker(client, request["id"], worker["id"]).status_code == 200


def test_a_failed_assignment_gives_its_count_back(client, customer, ranker, worker_accounts, monkeypatch):
    worker = _account_worker(client, worker_accounts)
    request = _created_request(client, customer)

    def failing_transition(*_args, **_kwargs):
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as patch:
        patch.setattr(db, "transition_service_request", failing_transition)
        assert _request_worker(client, request["id"], worker["id"]).status_code == 500
    assert security.STATE.worker_requests.retry_after(customer["id"]) == 0
    for _ in range(security.WORKER_REQUESTS_PER_CUSTOMER - 1):
        security.STATE.worker_requests.try_acquire(customer["id"])
    assert _request_worker(client, request["id"], worker["id"]).status_code == 200  # the 20th, not the 21st


def test_a_declined_worker_cannot_be_requested_again_for_a_day(client, customer, ranker, worker_accounts, db_path, clock):
    a = _account_worker(client, worker_accounts, name="A")
    b = _account_worker(client, worker_accounts, name="B")
    request = _created_request(client, customer)
    assert _request_worker(client, request["id"], a["id"]).status_code == 200
    declined = _as_worker(client, worker_accounts, a).post(f"{REQUESTS}/{request['id']}/decline", json={"worker_id": a["id"]})
    assert declined.status_code == 200
    before = _stored_request(db_path, request["id"])

    refused = _request_worker(client, request["id"], a["id"])
    _error(refused, 429, "worker_request_cooldown")
    assert int(refused.headers["Retry-After"]) == security.DECLINE_COOLDOWN_SECONDS
    assert _stored_request(db_path, request["id"]) == before  # still OPEN, unassigned
    # Only that pair: A for another request, and B for this one, are fine.
    assert _request_worker(client, _created_request(client, customer)["id"], a["id"]).status_code == 200
    assert _request_worker(client, request["id"], b["id"]).status_code == 200
    assert _as_worker(client, worker_accounts, b).post(
        f"{REQUESTS}/{request['id']}/decline", json={"worker_id": b["id"]}).status_code == 200
    clock.now += security.DECLINE_COOLDOWN_SECONDS
    assert _request_worker(client, request["id"], a["id"]).status_code == 200


def test_the_cooldown_is_recorded_under_the_lock_and_only_for_a_real_decline(client, customer, ranker, worker_accounts, monkeypatch):
    worker = _account_worker(client, worker_accounts)
    request = _created_request(client, customer)
    assert _request_worker(client, request["id"], worker["id"]).status_code == 200
    worker_client = _as_worker(client, worker_accounts, worker)
    seen = []
    real = db.decline_service_request

    def failing_decline(conn, request_id, worker_id):
        raise db.Conflict("invalid_request_state", "refused")

    with monkeypatch.context() as patch:
        patch.setattr(db, "decline_service_request", failing_decline)
        assert worker_client.post(f"{REQUESTS}/{request['id']}/decline", json={"worker_id": worker["id"]}).status_code == 409
    assert security.STATE.decline_cooldowns.retry_after(request["id"], worker["id"]) == 0

    def observed_decline(conn, request_id, worker_id):
        result = real(conn, request_id, worker_id)
        seen.append((conn.in_transaction, security.STATE.decline_cooldowns.retry_after(request_id, worker_id)))
        return result

    monkeypatch.setattr(db, "decline_service_request", observed_decline)
    assert worker_client.post(f"{REQUESTS}/{request['id']}/decline", json={"worker_id": worker["id"]}).status_code == 200
    assert seen == [(True, 0)]  # not yet recorded while the action ran ...
    assert security.STATE.decline_cooldowns.retry_after(request["id"], worker["id"]) > 0  # ... but before the response


def test_cooldown_records_are_thread_safe():
    cooldowns = security.DeclineCooldowns(seconds=100, max_entries=50)
    barrier = threading.Barrier(8)

    def record(thread):
        barrier.wait()
        for i in range(200):
            cooldowns.record(f"r{thread}-{i}", "w", now=0.0)

    threads = [threading.Thread(target=record, args=(t,)) for t in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(cooldowns._declined) <= 50  # bounded, never corrupted
    assert cooldowns.retry_after("r0-199", "w", now=10.0) in (0, 90)


# ===========================================================================
# G. Cancellation
# ===========================================================================

def test_a_foreign_request_cannot_be_cancelled_in_any_state(client, customer, customer_accounts, ranker, worker_accounts, db_path):
    worker = _account_worker(client, worker_accounts)
    customer_accounts.act_as(client, customer)
    request = _created_request(client, customer)
    assert _request_worker(client, request["id"], worker["id"]).status_code == 200
    before = _stored_request(db_path, request["id"])
    customer_accounts.sign_up(client, "Mallory")
    _error(client.post(f"{REQUESTS}/{request['id']}/cancel"), 404, "service_request_not_found")
    assert _stored_request(db_path, request["id"]) == before


def test_cancel_waits_for_a_concurrent_accept_and_never_overwrites_it(app, client, customer, customer_accounts, ranker, worker_accounts, db_path, monkeypatch):
    """The worker's accept holds the write lock from its assignment check
    to its commit; the customer's cancel needs the same lock for its
    ownership/state check and change. While the accept is paused, the cancel
    fails closed (lock timeout, nothing written); once it commits, the
    cancel sees ACCEPTED and cancels that."""
    worker = _account_worker(client, worker_accounts)
    customer_accounts.act_as(client, customer)
    request = _created_request(client, customer)
    assert _request_worker(client, request["id"], worker["id"]).status_code == 200
    loaded, release = threading.Event(), threading.Event()
    real = db.get_service_request_for_worker

    def paused(conn, request_id, worker_id):
        found = real(conn, request_id, worker_id)
        loaded.set()
        assert release.wait(timeout=30)
        return found

    outcome = {}
    worker_client = _as_worker(client, worker_accounts, worker)
    with monkeypatch.context() as patch:
        patch.setattr(db, "BUSY_TIMEOUT_SECONDS", 0.5)
        patch.setattr(db, "get_service_request_for_worker", paused)
        accept = threading.Thread(target=lambda: outcome.update(accept=worker_client.post(
            f"{REQUESTS}/{request['id']}/accept", json={"worker_id": worker["id"], "share_contact": True, "contact_phone": worker["phone"]})))
        accept.start()
        try:
            assert loaded.wait(timeout=30)
            blocked = client.post(f"{REQUESTS}/{request['id']}/cancel")
            assert (blocked.status_code, blocked.get_json()["error"]) == (500, "internal_error")
            assert _stored_request(db_path, request["id"])["status"] == "REQUESTED"
        finally:
            release.set()
            accept.join(timeout=30)
    assert outcome["accept"].status_code == 200
    cancelled = client.post(f"{REQUESTS}/{request['id']}/cancel").get_json()
    assert (cancelled["status"], cancelled["accepted_at"]) == ("CANCELLED", outcome["accept"].get_json()["accepted_at"])


def test_cancel_is_a_compare_and_set(db_path, client, customer, monkeypatch):
    """Even a stale read cannot overwrite a status that changed: the update
    is conditional on the status it read."""
    request = _created_request(client, customer)
    real = db.get_service_request

    def stale_then_changed(conn, request_id):
        current = real(conn, request_id)
        conn.execute("UPDATE service_request SET status = 'CANCELLED', cancelled_at = 'x' WHERE id = ?", (request_id,))
        return current

    with db.transaction(db_path) as conn:
        monkeypatch.setattr(db, "get_service_request", stale_then_changed)
        with pytest.raises(lifecycle.InvalidTransition):
            db.cancel_service_request(conn, request["id"])


# ===========================================================================
# H. JSON nesting and scalar create fields
# ===========================================================================

def _nested(depth: int):
    value = "x"
    for _ in range(depth):
        value = [value]
    return value


@pytest.mark.parametrize("path", [f"{AUTH}/login", f"{AUTH}/signup", REQUESTS])
def test_bodies_nested_more_than_four_deep_are_refused(client, customer, path, db_path):
    before = _count(db_path, "service_request")
    response = client.post(path, json={"phone": _nested(routes.MAX_JSON_DEPTH)}, headers={"Idempotency-Key": str(uuid.uuid4())})
    _error(response, 400, "malformed_request")
    assert _count(db_path, "service_request") == before


def test_nesting_up_to_four_reaches_the_field_checks(client):
    response = client.post(f"{AUTH}/login", json={"phone": _nested(routes.MAX_JSON_DEPTH - 1), "password": PASSWORD})
    _error(response, 401, "invalid_credentials")


def test_extreme_nesting_within_the_size_cap_is_a_400_not_a_500(client, customer, db_path):
    depth = (routes.MAX_REQUEST_BYTES - 100) // 2
    body = '{"description": ' + "[" * depth + "]" * depth + "}"
    assert len(body) <= routes.MAX_REQUEST_BYTES
    response = client.post(REQUESTS, data=body, content_type="application/json", headers={"Idempotency-Key": str(uuid.uuid4())})
    _error(response, 400, "malformed_request")
    assert _count(db_path, "service_request_idempotency") == 0


@pytest.mark.parametrize("value", [["Tap"], {"text": "Tap"}])
def test_a_keyed_create_needs_scalar_values_before_fingerprinting(client, customer, db_path, monkeypatch, value):
    monkeypatch.setattr(db, "service_request_fingerprint", lambda body: pytest.fail("fingerprinted"))
    response = _new_request(client, customer, key=str(uuid.uuid4()), description=value)
    _error(response, 400, "invalid_field")
    assert _count(db_path, "service_request_idempotency") == 0


def test_nesting_check_is_iterative():
    deep = _nested(100_000)
    assert security.nesting_exceeds(deep, 4) and not security.nesting_exceeds({"a": ["b"]}, 2)
    assert security.nesting_exceeds({"a": ["b"]}, 1)


# ===========================================================================
# H. Version-4 idempotency keys
# ===========================================================================

@pytest.mark.parametrize("key", [
    "00000000-0000-0000-0000-000000000000",                 # nil
    str(uuid.uuid1()),                                      # time-based
    str(uuid.uuid3(uuid.NAMESPACE_URL, "x")),               # name-based
    str(uuid.uuid5(uuid.NAMESPACE_URL, "x")),
    "4f1c0a2e-8b7d-4c3e-0f1a-2b3c4d5e6f70",                 # version nibble 4, wrong variant
], ids=["nil", "v1", "v3", "v5", "v4-ncs-variant"])
def test_a_new_request_needs_a_version_4_key(client, customer, db_path, key):
    body = _error(_new_request(client, customer, key=key), 400, "invalid_idempotency_key")
    assert "version-4" in body["message"]
    assert (_count(db_path, "service_request"), _count(db_path, "service_request_idempotency")) == (0, 0)


def test_a_version_4_key_creates_and_replays(client, customer):
    key = str(uuid.uuid4())
    created = _new_request(client, customer, key=key)
    replay = _new_request(client, customer, key=key)
    assert (created.status_code, replay.status_code) == (201, 200)
    assert replay.get_json() == created.get_json()


def test_a_request_committed_under_an_older_non_v4_key_still_replays(client, customer, db_path):
    legacy_key = str(uuid.uuid1())
    body = {"customer_id": customer["id"], "description": "Ceiling fan sparks", "zone_id": "koramangala",
            "category_id": "electrical"}
    with db.transaction(db_path, immediate=True) as conn:
        stored = db.create_keyed_service_request(
            conn, idempotency_key=legacy_key, payload_sha256=db.service_request_fingerprint(body), **body,
        )
    replay = client.post(REQUESTS, json=body, headers={"Idempotency-Key": legacy_key})
    assert (replay.status_code, replay.headers["Idempotent-Replayed"]) == (200, "true")
    assert replay.get_json() == stored
    lookup = client.get(f"{API}/service-request-by-key", headers={"Idempotency-Key": legacy_key})
    assert lookup.status_code == 200 and lookup.get_json() == stored
    _error(client.post(REQUESTS, json=body | {"description": "Other"}, headers={"Idempotency-Key": legacy_key}),
           409, "idempotency_key_reused")


# ===========================================================================
# Unit: the in-memory limiter
# ===========================================================================

def test_sliding_window_limiter():
    limiter = security.SlidingWindowLimiter(limit=2, window_seconds=10, max_keys=3)
    assert limiter.try_acquire("a", now=0) == 0 and limiter.try_acquire("a", now=4) == 0
    assert limiter.try_acquire("a", now=5) == 5        # until the event at 0 leaves
    assert limiter.retry_after("a", now=9.5) == 1
    assert limiter.try_acquire("a", now=10) == 0       # it has left
    limiter.release("a")
    assert limiter.retry_after("a", now=10) == 0
    limiter.clear("a")
    for key in ("b", "c", "d", "e"):
        limiter.try_acquire(key, now=20)
    assert len(limiter._events) <= 3                    # bounded
