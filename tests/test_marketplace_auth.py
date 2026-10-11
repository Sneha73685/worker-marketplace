"""
The authentication core (marketplace/auth.py): password hashing, session
tokens and session resolution, against a temporary SQLite file -- never
the developer's instance/marketplace.db. Every time is explicit; no test
depends on the wall clock.

Hashing uses a cheap pbkdf2 method (monkeypatched) except where the
production scrypt default itself is under test.
"""

import dataclasses
import hashlib
import inspect
import re
import sqlite3
import threading
from datetime import datetime, timedelta, timezone

import pytest
from werkzeug.security import check_password_hash, generate_password_hash

from marketplace import auth, db
from marketplace.db import Conflict, NotFound, ValidationError

PRODUCTION_HASH_METHOD = auth.PASSWORD_HASH_METHOD  # read before any test patches it
CHEAP_HASH_METHOD = "pbkdf2:sha256:1"
PASSWORD = "correct horse battery"
NOW = datetime(2026, 10, 11, 12, 0, tzinfo=timezone.utc)
TICK = timedelta(microseconds=1)
TOKEN_SHAPE = re.compile(r"[A-Za-z0-9_-]{43}")


@pytest.fixture(autouse=True)
def cheap_hashing(monkeypatch):
    monkeypatch.setattr(auth, "PASSWORD_HASH_METHOD", CHEAP_HASH_METHOD)


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "marketplace.db"
    db.init_db(path)
    return path


def _signup(db_path, *, phone="9800000000", password=PASSWORD, role="customer"):
    password_hash = auth.hash_password(password)  # before the write lock, as callers must
    profile = {"name": "Asha", "zone_id": "jayanagar"} if role == "customer" else {
        "name": "Ravi", "zone_id": "jayanagar", "service_radius_km": 8, "category_id": "plumbing",
        "years_experience": 6, "price": 400, "skills": ["plumbing_leak_repair"],
    }
    with db.transaction(db_path, immediate=True) as conn:
        return db.create_account_with_profile(conn, role=role, phone=phone, password_hash=password_hash, profile=profile)


@pytest.fixture
def account(db_path):
    return _signup(db_path)["account"]


def _issue(db_path, account_id, *, now=NOW, replacing_token=None) -> auth.IssuedSession:
    with db.transaction(db_path) as conn:
        return auth.create_authenticated_session(conn, account_id, now=now, replacing_token=replacing_token)


def _resolve(db_path, token, *, now):
    with db.transaction(db_path) as conn:
        return auth.resolve_session(conn, token, now=now)


def _session_row(db_path, session_id) -> dict:
    with db.transaction(db_path) as conn:
        return dict(conn.execute("SELECT * FROM auth_session WHERE id = ?", (session_id,)).fetchone())


def _set(db_path, table, row_id, **values):
    assignments = ", ".join(f"{column} = ?" for column in values)
    with db.transaction(db_path) as conn:
        conn.execute(f"UPDATE {table} SET {assignments} WHERE id = ?", (*values.values(), row_id))


def _database_text(db_path) -> str:
    """Every value stored in every table, as text."""
    with db.transaction(db_path) as conn:
        tables = [row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        return "\n".join(
            repr(tuple(row)) for table in tables for row in conn.execute(f"SELECT * FROM {table}")
        )


class ExplodingConnection:
    """Stands in for a connection that must not be used at all."""

    in_transaction = True

    def execute(self, *args, **kwargs):
        raise AssertionError("the database was accessed")


# ---------------------------------------------------------------------------
# Passwords
# ---------------------------------------------------------------------------

def test_hash_and_verify_a_password():
    first, second = auth.hash_password(PASSWORD), auth.hash_password(PASSWORD)
    assert first.startswith("pbkdf2:sha256:1$") and PASSWORD not in first
    assert first != second  # salted
    assert auth.verify_password(first, PASSWORD) and auth.verify_password(second, PASSWORD)
    assert not auth.verify_password(first, PASSWORD + "!")
    assert not auth.verify_password(first, PASSWORD.upper())
    assert not auth.verify_password(first, " " + PASSWORD)  # never trimmed


def test_production_hashing_is_werkzeug_scrypt_and_storable(db_path, monkeypatch):
    assert PRODUCTION_HASH_METHOD == "scrypt"
    monkeypatch.setattr(auth, "PASSWORD_HASH_METHOD", PRODUCTION_HASH_METHOD)
    password_hash = auth.hash_password(PASSWORD)
    assert password_hash.startswith("scrypt:32768:8:1$")
    assert auth.verify_password(password_hash, PASSWORD) and not auth.verify_password(password_hash, "x" * 12)
    with db.transaction(db_path, immediate=True) as conn:
        created = db.create_account_with_profile(
            conn, role="customer", phone="9800000000", password_hash=password_hash,
            profile={"name": "Asha", "zone_id": "jayanagar"},
        )
    assert created["account"]["password_hash"] == password_hash


@pytest.mark.parametrize("password", ["p" * 11, "p" * 129, "", None, 123456789012, "p" * 11 + "\ud800"])
def test_invalid_passwords_are_refused_before_hashing(monkeypatch, password):
    monkeypatch.setattr(auth, "generate_password_hash", lambda *a, **k: pytest.fail("hashed an invalid password"))
    with pytest.raises(ValidationError):
        auth.hash_password(password)


@pytest.mark.parametrize("password", [None, 12345678901234, b"correct horse battery", "p" * 129, "p" * 100_000])
def test_verify_refuses_non_strings_and_over_long_passwords_without_hashing(monkeypatch, password):
    password_hash = auth.hash_password(PASSWORD)
    monkeypatch.setattr(auth, "check_password_hash", lambda *a: pytest.fail("hashed an unusable password"))
    assert auth.verify_password(password_hash, password) is False


CONFIRMED_MALFORMED_HASHES = [  # each passed the old pattern and made Werkzeug raise
    "scrypt:abc$salt$00", "scrypt:1:2$salt$00", "pbkdf2:sha256:1:2:3$salt$00", "pbkdf2:nosuchhash:1$salt$00",
]
OVER_COST_OR_UNPARSEABLE_HASHES = [
    "scrypt:131072:8:1$salt$00",        # n above SCRYPT_MAX_N
    "scrypt:32768:9:1$salt$00",         # r above SCRYPT_MAX_R
    "scrypt:32768:8:3$salt$00",         # p above SCRYPT_MAX_P
    "scrypt:3:8:1$salt$00",             # n not a power of two (hashlib refuses it)
    "scrypt:24576:8:1$salt$00",         # n not a power of two, inside the range
    "scrypt:1:8:1$salt$00",             # n below SCRYPT_MIN_N (and not a valid scrypt n at all)
    "scrypt:2:1:1$salt$00",             # powers of two below SCRYPT_MIN_N: syntactically valid, but
    "scrypt:2:8:1$salt$00",             # Werkzeug's maxmem refuses the small ones ("memory limit
    "scrypt:4:1:2$salt$00",             # exceeded") and the floor refuses the rest
    "scrypt:64:8:1$salt$00",
    "scrypt:8192:8:1$salt$00",          # SCRYPT_MIN_N / 2
    "scrypt:65536:1:1$salt$00",         # n >= 2**(16*r) (hashlib refuses it)
    "scrypt:0:8:1$salt$00",
    "pbkdf2:sha256:2000001$salt$00",    # above PBKDF2_MAX_ITERATIONS
    "pbkdf2:sha256:0$salt$00",
    "pbkdf2:sha256:01$salt$00",         # leading zero
    "pbkdf2:sha1:1$salt$00",            # unsupported digest
    "pbkdf2:sha256$salt$00",            # no iteration count
    "pbkdf2:sha256:99999999999$salt$00",
]


@pytest.mark.parametrize("stored", [
    "", "plaintext", "scrypt:32768:8:1", "pbkdf2:sha256:1$salt", None, 12345, b"scrypt:32768:8:1$salt$00",
    *CONFIRMED_MALFORMED_HASHES, *OVER_COST_OR_UNPARSEABLE_HASHES,
])
def test_verify_against_a_malformed_stored_hash_is_false(stored):
    assert auth.verify_password(stored, PASSWORD) is False


@pytest.mark.parametrize("stored", [None, 12345, *CONFIRMED_MALFORMED_HASHES, *OVER_COST_OR_UNPARSEABLE_HASHES])
def test_unsupported_stored_hashes_never_reach_werkzeug(monkeypatch, stored):
    monkeypatch.setattr(auth, "check_password_hash", lambda *a: pytest.fail("verified an unsupported stored hash"))
    assert auth.verify_password(stored, PASSWORD) is False


def test_a_value_error_from_werkzeug_is_a_failed_check_without_echoing_secrets(monkeypatch):
    stored = auth.hash_password(PASSWORD)

    def refuse(password_hash, password):
        raise ValueError("hashlib refused the parameters")

    monkeypatch.setattr(auth, "check_password_hash", refuse)
    assert auth.verify_password(stored, PASSWORD) is False


@pytest.mark.parametrize("error", [RuntimeError("bug"), sqlite3.OperationalError("database is locked"), MemoryError()])
def test_verify_password_does_not_swallow_unrelated_errors(monkeypatch, error):
    stored = auth.hash_password(PASSWORD)

    def fail(password_hash, password):
        raise error

    monkeypatch.setattr(auth, "check_password_hash", fail)
    with pytest.raises(type(error)):
        auth.verify_password(stored, PASSWORD)


@pytest.mark.parametrize("corrupted", [
    *CONFIRMED_MALFORMED_HASHES, "scrypt:131072:8:1$salt$00", "pbkdf2:sha256:99999999999$salt$00",
])
def test_a_corrupted_stored_hash_fails_verification_safely(db_path, account, corrupted):
    # Written behind the data layer's back, as corruption would be.
    _set(db_path, "account", account["id"], password_hash=corrupted)
    with db.transaction(db_path) as conn:
        stored = db.get_account(conn, account["id"])["password_hash"]
    assert stored == corrupted
    assert auth.verify_password(stored, PASSWORD) is False


def test_the_dummy_check_does_the_same_hash_work_and_never_succeeds(monkeypatch):
    calls = []
    real_check = auth.check_password_hash

    def spy(password_hash, password):
        calls.append(password_hash)
        return real_check(password_hash, password)

    monkeypatch.setattr(auth, "check_password_hash", spy)
    assert auth.verify_dummy_password(PASSWORD) is False
    assert auth.verify_dummy_password("anything at all") is False
    assert len(calls) == 2 and calls[0].startswith(f"{CHEAP_HASH_METHOD}$")  # the configured method's cost
    assert auth.verify_dummy_password(None) is False  # unusable input: no work, still False


def test_no_plaintext_password_is_stored(db_path, account):
    assert PASSWORD not in _database_text(db_path)
    assert auth.verify_password(account["password_hash"], PASSWORD)


# ---------------------------------------------------------------------------
# Stored password hashes must be Werkzeug encodings (db._require_password_hash)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("password_hash", [
    PASSWORD,                                   # a plaintext password
    "correct-horse-battery-staple",
    "md5$salt$0123456789abcdef",
    "bcrypt:12$salt$0123456789abcdef",
    "scrypt:32768:8:1",                         # no salt or digest
    "scrypt:32768:8:1$salt",
    "scrypt:32768:8:1$salt$NOTHEX",
    "scrypt:32768:8:1$sa lt$0123456789abcdef",
    " scrypt:32768:8:1$salt$0123456789abcdef",
    "scrypt:32768:8:1$$0123456789abcdef",      # empty salt
    "scrypt:32768:8:1$salt$",                  # empty digest
    "",
    None,
    12345,
    b"scrypt:32768:8:1$salt$0123456789abcdef",
    *CONFIRMED_MALFORMED_HASHES,
    *OVER_COST_OR_UNPARSEABLE_HASHES,
])
def test_the_data_layer_refuses_anything_but_a_werkzeug_hash(db_path, password_hash):
    with pytest.raises(ValidationError, match="password_hash"), db.transaction(db_path, immediate=True) as conn:
        db.create_account_with_profile(
            conn, role="customer", phone="9800000000", password_hash=password_hash,
            profile={"name": "Asha", "zone_id": "jayanagar"},
        )
    with db.transaction(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM account").fetchone()[0] == 0


@pytest.mark.parametrize("method", [CHEAP_HASH_METHOD, "pbkdf2:sha512:1", "pbkdf2:sha256", "scrypt:16384:8:1"])
def test_the_data_layer_accepts_werkzeug_hashes(db_path, monkeypatch, method):
    monkeypatch.setattr(auth, "PASSWORD_HASH_METHOD", method)
    account = _signup(db_path)["account"]
    assert db.is_supported_password_hash(account["password_hash"])
    assert auth.verify_password(account["password_hash"], PASSWORD)


@pytest.mark.parametrize("stored", [
    "scrypt:32768:8:1$salt$00",                             # the production parameters
    f"scrypt:{db.SCRYPT_MAX_N}:{db.SCRYPT_MAX_R}:{db.SCRYPT_MAX_P}$salt$00",  # every ceiling at once
    f"scrypt:{db.SCRYPT_MIN_N}:1:1$salt$00",                # the floor, with the smallest r and p
    "scrypt:32768:1:1$salt$00",                             # n just below 2**(16*r) for r = 1
    f"pbkdf2:sha256:{db.PBKDF2_MAX_ITERATIONS}$salt$00",
    "pbkdf2:sha512:1$salt$00",
    "pbkdf2:sha256:1$aZ09$0123456789abcdef",
])
def test_supported_hash_boundaries(stored):
    assert db.is_supported_password_hash(stored)


def test_the_scrypt_floor_is_the_documented_value():
    assert db.SCRYPT_MIN_N == 2**14 and db.SCRYPT_MIN_N <= 32768 <= db.SCRYPT_MAX_N  # production n inside


@pytest.mark.parametrize("n", [2**exponent for exponent in range(1, 14)])  # 2 .. SCRYPT_MIN_N / 2
@pytest.mark.parametrize(("r", "p"), [(1, 1), (8, 1), (1, 2), (8, 2)])
def test_scrypt_work_factors_below_the_floor_are_refused(n, r, p):
    assert not db.is_supported_password_hash(f"scrypt:{n}:{r}:{p}$salt$00")


@pytest.mark.parametrize("n", [2, 4, 64])
def test_small_powers_of_two_are_unverifiable_in_werkzeug(n):
    # Why the floor is a compatibility requirement, not only a security one.
    with pytest.raises(ValueError, match="memory limit exceeded"):
        generate_password_hash("correct horse battery", method=f"scrypt:{n}:8:1")


# Every boundary of the accepted scrypt range: n at the floor and the
# ceiling, r and p at their minimum and maximum, kept to n < 2**(16*r)
# (for r = 1 the largest such n is 2**15, so it stands in for the ceiling).
SCRYPT_BOUNDARY_COMBINATIONS = [
    (n, r, p)
    for n in (db.SCRYPT_MIN_N, 2**15, db.SCRYPT_MAX_N)
    for r in (1, db.SCRYPT_MAX_R)
    for p in (1, db.SCRYPT_MAX_P)
    if n < 2 ** (16 * r) and (n != 2**15 or r == 1)
]


def test_the_boundary_combinations_cover_every_edge():
    assert sorted(SCRYPT_BOUNDARY_COMBINATIONS) == [
        (2**14, 1, 1), (2**14, 1, 2), (2**14, 8, 1), (2**14, 8, 2),
        (2**15, 1, 1), (2**15, 1, 2),
        (2**16, 8, 1), (2**16, 8, 2),
    ]


@pytest.mark.parametrize(("n", "r", "p"), SCRYPT_BOUNDARY_COMBINATIONS)
def test_every_accepted_scrypt_boundary_verifies_in_werkzeug(n, r, p):
    # A genuine Werkzeug hash at each boundary: the validator accepts it,
    # and it verifies -- right password True, wrong password False -- with
    # no exception, directly and through verify_password.
    stored = generate_password_hash(PASSWORD, method=f"scrypt:{n}:{r}:{p}")
    assert stored.startswith(f"scrypt:{n}:{r}:{p}$")
    assert db.is_supported_password_hash(stored)
    assert check_password_hash(stored, PASSWORD) is True
    assert check_password_hash(stored, PASSWORD + "!") is False
    assert auth.verify_password(stored, PASSWORD) is True
    assert auth.verify_password(stored, PASSWORD + "!") is False


@pytest.mark.parametrize(("n", "r", "p"), [(db.SCRYPT_MAX_N, 1, 1), (db.SCRYPT_MAX_N, 1, 2)])
def test_the_n_below_2_to_the_16r_rule_agrees_with_hashlib(n, r, p):
    # Just outside the accepted range for r = 1: refused by the validator
    # and unusable in Werkzeug alike.
    assert not db.is_supported_password_hash(f"scrypt:{n}:{r}:{p}$salt$00")
    with pytest.raises(ValueError):
        generate_password_hash(PASSWORD, method=f"scrypt:{n}:{r}:{p}")


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------

def test_tokens_are_43_url_safe_characters_and_unique():
    tokens = {auth.generate_session_token() for _ in range(2000)}
    assert len(tokens) == 2000
    assert all(TOKEN_SHAPE.fullmatch(token) for token in tokens)


def test_a_token_is_stored_as_its_sha256():
    token = auth.generate_session_token()
    assert auth.hash_session_token(token) == hashlib.sha256(token.encode("ascii")).hexdigest()


MALFORMED_TOKENS = [
    None, "", "short", 12345, b"x" * 43, "x" * 42, "x" * 44, "x" * 42 + "=", "x" * 42 + " ", "x" * 42 + "é",
    "x" * 42 + ".", " " + "x" * 42,
]


@pytest.mark.parametrize("token", MALFORMED_TOKENS)
def test_malformed_tokens_never_reach_the_database(token):
    assert not auth.is_well_formed_token(token)
    with pytest.raises(ValueError):
        auth.hash_session_token(token)
    assert auth.resolve_session(ExplodingConnection(), token, now=NOW) is None
    assert auth.revoke_session_token(ExplodingConnection(), token, now=NOW) is False


def test_only_the_digest_is_stored_and_it_is_not_the_session_id(db_path, account):
    issued = _issue(db_path, account["id"])
    row = _session_row(db_path, issued.identity.session_id)
    assert row["token_sha256"] == auth.hash_session_token(issued.token)
    assert row["id"] != issued.token and row["id"] == issued.identity.session_id
    assert issued.token not in _database_text(db_path)


# ---------------------------------------------------------------------------
# Creating and resolving sessions
# ---------------------------------------------------------------------------

def test_a_new_session_expires_14_days_after_now(db_path, account):
    issued = _issue(db_path, account["id"])
    assert TOKEN_SHAPE.fullmatch(issued.token)
    assert issued.identity == auth.Identity(
        account_id=account["id"], role="customer", customer_id=account["customer_id"], worker_id=None,
        session_id=issued.identity.session_id, session_expires_at=NOW + timedelta(days=14),
    )
    row = _session_row(db_path, issued.identity.session_id)
    assert row["created_at"] == row["last_seen_at"] == db._timestamp(NOW)
    assert row["expires_at"] == db._timestamp(NOW + auth.SESSION_LIFETIME)
    assert auth.SESSION_LIFETIME == timedelta(days=14) and auth.SESSION_IDLE_TIMEOUT == timedelta(hours=72)


def test_a_worker_session_resolves_to_the_worker(db_path):
    worker_account = _signup(db_path, role="worker", phone="9811111111")["account"]
    identity = _resolve(db_path, _issue(db_path, worker_account["id"]).token, now=NOW + timedelta(minutes=1))
    assert (identity.role, identity.worker_id, identity.customer_id) == ("worker", worker_account["worker_id"], None)


def test_a_valid_session_resolves_to_its_identity(db_path, account):
    issued = _issue(db_path, account["id"])
    assert _resolve(db_path, issued.token, now=NOW + timedelta(minutes=1)) == issued.identity


def test_an_unknown_well_formed_token_is_anonymous(db_path, account):
    _issue(db_path, account["id"])
    assert _resolve(db_path, auth.generate_session_token(), now=NOW) is None


def test_no_session_for_an_unknown_or_disabled_account(db_path, account):
    with pytest.raises(NotFound):
        _issue(db_path, "no-such-account")
    with db.transaction(db_path) as conn:
        db.disable_account(conn, account["id"], now=NOW)
    with pytest.raises(Conflict) as error:
        _issue(db_path, account["id"], now=NOW + timedelta(minutes=1))
    assert error.value.code == "account_disabled"


def test_a_revoked_session_is_anonymous(db_path, account):
    issued = _issue(db_path, account["id"])
    with db.transaction(db_path) as conn:
        db.revoke_session(conn, issued.identity.session_id, now=NOW)
    assert _resolve(db_path, issued.token, now=NOW + timedelta(minutes=1)) is None


@pytest.mark.parametrize(("offset", "valid"), [
    (-TICK, True), (timedelta(0), False), (TICK, False), (timedelta(days=1), False),
])
def test_absolute_expiry_boundary(db_path, account, offset, valid):
    issued = _issue(db_path, account["id"])
    now = NOW + auth.SESSION_LIFETIME + offset
    _set(db_path, "auth_session", issued.identity.session_id, last_seen_at=db._timestamp(now - timedelta(hours=1)))
    assert (_resolve(db_path, issued.token, now=now) is not None) is valid


@pytest.mark.parametrize(("idle_for", "valid"), [
    (auth.SESSION_IDLE_TIMEOUT - TICK, True),
    (auth.SESSION_IDLE_TIMEOUT, True),           # exactly at the cutoff: last_seen_at == now - 72h is not idle
    (auth.SESSION_IDLE_TIMEOUT + TICK, False),
    (timedelta(days=5), False),
])
def test_idle_timeout_boundary(db_path, account, idle_for, valid):
    issued = _issue(db_path, account["id"])
    before = _session_row(db_path, issued.identity.session_id)
    assert (_resolve(db_path, issued.token, now=NOW + idle_for) is not None) is valid
    after = _session_row(db_path, issued.identity.session_id)
    assert after["last_seen_at"] == (db._timestamp(NOW + idle_for) if valid else before["last_seen_at"])


def test_an_idle_session_cannot_be_revived(db_path, account):
    issued = _issue(db_path, account["id"])
    later = NOW + auth.SESSION_IDLE_TIMEOUT + timedelta(minutes=1)
    assert _resolve(db_path, issued.token, now=later) is None
    assert _resolve(db_path, issued.token, now=later + timedelta(minutes=10)) is None
    assert _session_row(db_path, issued.identity.session_id)["last_seen_at"] == db._timestamp(NOW)


# ---------------------------------------------------------------------------
# last_seen_at throttling and ordering
# ---------------------------------------------------------------------------

def _resolve_counting_writes(db_path, token, *, now):
    with db.transaction(db_path) as conn:
        before = conn.total_changes
        identity = auth.resolve_session(conn, token, now=now)
        return identity, conn.total_changes - before


def test_last_seen_is_written_at_most_every_five_minutes(db_path, account):
    issued = _issue(db_path, account["id"])
    interval = auth.LAST_SEEN_UPDATE_INTERVAL
    assert interval == timedelta(minutes=5)

    identity, writes = _resolve_counting_writes(db_path, issued.token, now=NOW + interval - TICK)
    assert identity is not None and writes == 0
    assert _session_row(db_path, issued.identity.session_id)["last_seen_at"] == db._timestamp(NOW)

    identity, writes = _resolve_counting_writes(db_path, issued.token, now=NOW + interval)  # exactly 5 minutes
    assert identity is not None and writes == 1
    assert _session_row(db_path, issued.identity.session_id)["last_seen_at"] == db._timestamp(NOW + interval)

    identity, writes = _resolve_counting_writes(db_path, issued.token, now=NOW + interval + timedelta(minutes=2))
    assert identity is not None and writes == 0


def test_an_out_of_order_request_never_moves_last_seen_backwards(db_path, account):
    issued = _issue(db_path, account["id"])
    later = NOW + timedelta(hours=1)
    assert _resolve(db_path, issued.token, now=later) is not None          # last seen: +1h
    earlier = NOW + timedelta(minutes=30)                                   # a request that arrives late
    identity, writes = _resolve_counting_writes(db_path, issued.token, now=earlier)
    assert identity is not None and writes == 0
    assert _session_row(db_path, issued.identity.session_id)["last_seen_at"] == db._timestamp(later)


def test_touch_session_itself_never_moves_last_seen_backwards(db_path, account):
    issued = _issue(db_path, account["id"])
    _set(db_path, "auth_session", issued.identity.session_id, last_seen_at=db._timestamp(NOW + timedelta(hours=1)))
    with db.transaction(db_path) as conn:
        assert db.touch_session(
            conn, issued.identity.session_id, now=NOW + timedelta(minutes=10),
            idle_cutoff=NOW - auth.SESSION_IDLE_TIMEOUT,
        )
    assert _session_row(db_path, issued.identity.session_id)["last_seen_at"] == db._timestamp(NOW + timedelta(hours=1))


def test_a_refused_last_seen_write_means_not_signed_in(db_path, account, monkeypatch):
    # The session changed between the read and the throttled write (for
    # example revoked by a concurrent sign-out): the resolver must not
    # report it as signed in.
    issued = _issue(db_path, account["id"])
    monkeypatch.setattr(db, "touch_session", lambda conn, session_id, *, now, idle_cutoff: False)
    assert _resolve(db_path, issued.token, now=NOW + timedelta(minutes=10)) is None


# ---------------------------------------------------------------------------
# Disabled accounts, including races
# ---------------------------------------------------------------------------

def test_disabling_an_account_ends_its_sessions(db_path, account):
    first, second = _issue(db_path, account["id"]), _issue(db_path, account["id"])
    with db.transaction(db_path) as conn:
        disabled = db.disable_account(conn, account["id"], now=NOW + timedelta(minutes=1))
    assert disabled["disabled_at"] == db._timestamp(NOW + timedelta(minutes=1))
    for issued in (first, second):
        assert _resolve(db_path, issued.token, now=NOW + timedelta(minutes=2)) is None
        assert _session_row(db_path, issued.identity.session_id)["revoked_at"] == disabled["disabled_at"]


def test_a_surviving_session_of_a_disabled_account_never_resolves(db_path, account):
    # The state a race can leave: the account is disabled but one session
    # row escaped revocation. It is refused both inside the write throttle
    # (no write) and when a write is due -- and is never refreshed.
    issued = _issue(db_path, account["id"])
    _set(db_path, "account", account["id"], disabled_at=db._timestamp(NOW))
    assert _session_row(db_path, issued.identity.session_id)["revoked_at"] is None
    assert _resolve(db_path, issued.token, now=NOW + timedelta(minutes=1)) is None
    assert _resolve(db_path, issued.token, now=NOW + timedelta(hours=1)) is None
    with db.transaction(db_path) as conn:
        assert not db.touch_session(
            conn, issued.identity.session_id, now=NOW + timedelta(hours=1), idle_cutoff=NOW - auth.SESSION_IDLE_TIMEOUT,
        )
    assert _session_row(db_path, issued.identity.session_id)["last_seen_at"] == db._timestamp(NOW)


def test_a_session_created_from_a_stale_account_read_still_never_resolves(db_path, account, monkeypatch):
    # The disable commits between create_session's account check and its
    # insert: reproduced by serving create_session the pre-disable row.
    with db.transaction(db_path) as conn:
        stale = db.get_account(conn, account["id"])
        db.disable_account(conn, account["id"], now=NOW)
    real_get_account = db.get_account
    monkeypatch.setattr(
        db, "get_account",
        lambda conn, account_id: stale if account_id == account["id"] else real_get_account(conn, account_id),
    )
    issued = _issue(db_path, account["id"], now=NOW + timedelta(seconds=1))  # the row is written
    monkeypatch.setattr(db, "get_account", real_get_account)
    assert _session_row(db_path, issued.identity.session_id)["revoked_at"] is None
    assert _resolve(db_path, issued.token, now=NOW + timedelta(seconds=2)) is None
    assert _resolve(db_path, issued.token, now=NOW + timedelta(hours=1)) is None


def _resolve_without_writes(db_path, token, *, now):
    """Resolve and also report whether the call wrote to the database: with
    no write, only the resolver's own checks decided the result."""
    with db.transaction(db_path) as conn:
        before = conn.total_changes
        identity = auth.resolve_session(conn, token, now=now)
        return identity, conn.total_changes == before


def _run_together(*targets):
    """Run each target on its own thread; re-raise the first failure."""
    failures = []

    def guarded(target):
        try:
            target()
        except BaseException as error:  # noqa: BLE001 -- reported to the test below
            failures.append(error)

    threads = [threading.Thread(target=guarded, args=(target,), name=target.__name__) for target in targets]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
        assert not thread.is_alive(), f"{thread.name} did not finish"
    if failures:
        raise failures[0]


def test_a_disable_committed_between_the_sign_in_check_and_insert_never_resolves(db_path, monkeypatch):
    # The real interleaving, forced with events on two connections: the
    # sign-in thread reads the (still active) account, the disable thread
    # then commits on its own connection, and only then does the sign-in
    # insert its session. Every round must leave exactly that dangerous
    # state -- an unrevoked session of a disabled account -- and the token
    # must resolve to nobody, inside the 5-minute write throttle (decided
    # by the resolver alone, no write) and after it.
    real_get_account = db.get_account
    rounds = 5
    interleaved = 0
    for attempt in range(rounds):
        account_id = _signup(db_path, phone=f"98000{attempt:05d}")["account"]["id"]
        read_done, disable_committed = threading.Event(), threading.Event()
        issued = []

        def get_account(conn, wanted_id, account_id=account_id, read_done=read_done, committed=disable_committed):
            row = real_get_account(conn, wanted_id)
            if threading.current_thread().name == "sign_in" and wanted_id == account_id:
                read_done.set()
                assert committed.wait(10), "the disable never committed"
            return row

        monkeypatch.setattr(db, "get_account", get_account)

        def sign_in(account_id=account_id, issued=issued):
            issued.append(_issue(db_path, account_id, now=NOW))

        def disable(account_id=account_id, read_done=read_done, committed=disable_committed):
            assert read_done.wait(10), "the sign-in never read the account"
            with db.transaction(db_path) as conn:
                db.disable_account(conn, account_id, now=NOW)
            committed.set()

        _run_together(sign_in, disable)
        monkeypatch.setattr(db, "get_account", real_get_account)

        [session] = issued
        row = _session_row(db_path, session.identity.session_id)
        with db.transaction(db_path) as conn:
            disabled_at = db.get_account(conn, account_id)["disabled_at"]
        if row["revoked_at"] is None and disabled_at is not None:
            interleaved += 1
        identity, no_write = _resolve_without_writes(db_path, session.token, now=NOW + timedelta(minutes=1))
        assert identity is None and no_write
        assert _resolve(db_path, session.token, now=NOW + timedelta(minutes=10)) is None
        assert _session_row(db_path, session.identity.session_id)["last_seen_at"] == db._timestamp(NOW)
    assert interleaved == rounds


def test_free_running_disable_and_sign_in_never_leave_a_usable_session(db_path):
    # The same two operations released together with no forced order. This
    # proves the invariant for whatever orders SQLite actually produces.
    # Which order occurs is up to the scheduler, so no particular order is
    # required -- the counts below only check that every round finished one
    # way or the other (the forced test above covers the dangerous order
    # deterministically).
    outcomes = {"refused": 0, "signed_in": 0}
    for attempt in range(15):
        account_id = _signup(db_path, phone=f"98100{attempt:05d}")["account"]["id"]
        barrier = threading.Barrier(2)
        issued, refused = [], []

        def disable(account_id=account_id, barrier=barrier):
            barrier.wait()
            with db.transaction(db_path) as conn:
                db.disable_account(conn, account_id, now=NOW)

        def sign_in(account_id=account_id, barrier=barrier, issued=issued, refused=refused):
            barrier.wait()
            try:
                issued.append(_issue(db_path, account_id, now=NOW))
            except Conflict as error:
                refused.append(error.code)

        _run_together(disable, sign_in)
        assert len(issued) + len(refused) == 1 and set(refused) <= {"account_disabled"}
        outcomes["refused" if refused else "signed_in"] += 1
        for session in issued:
            identity, no_write = _resolve_without_writes(db_path, session.token, now=NOW + timedelta(minutes=1))
            assert identity is None and no_write
            assert _resolve(db_path, session.token, now=NOW + timedelta(minutes=10)) is None
    assert sum(outcomes.values()) == 15


# ---------------------------------------------------------------------------
# Signing out, rotation, revoke-all, cleanup
# ---------------------------------------------------------------------------

def test_signing_out_revokes_the_token(db_path, account):
    issued = _issue(db_path, account["id"])
    with db.transaction(db_path) as conn:
        assert auth.revoke_session_token(conn, issued.token, now=NOW + timedelta(minutes=1)) is True
        assert auth.revoke_session_token(conn, issued.token, now=NOW + timedelta(minutes=2)) is False  # already out
        assert auth.revoke_session_token(conn, auth.generate_session_token(), now=NOW) is False      # unknown
    assert _resolve(db_path, issued.token, now=NOW + timedelta(minutes=3)) is None
    assert _session_row(db_path, issued.identity.session_id)["revoked_at"] == db._timestamp(NOW + timedelta(minutes=1))


def test_signing_in_again_rotates_the_presented_session(db_path, account):
    old = _issue(db_path, account["id"])
    new = _issue(db_path, account["id"], now=NOW + timedelta(minutes=1), replacing_token=old.token)
    assert new.token != old.token and new.identity.session_id != old.identity.session_id
    assert _resolve(db_path, old.token, now=NOW + timedelta(minutes=2)) is None
    assert _resolve(db_path, new.token, now=NOW + timedelta(minutes=2)) == new.identity


@pytest.mark.parametrize("target", ["unknown", "disabled"])
def test_a_failed_rotation_rolls_back_with_the_callers_transaction(db_path, account, monkeypatch, target):
    old = _issue(db_path, account["id"])
    if target == "unknown":
        target_id, expected = "no-such-account", NotFound
    else:
        target_id, expected = _signup(db_path, phone="9811111111")["account"]["id"], Conflict
        with db.transaction(db_path) as conn:
            db.disable_account(conn, target_id, now=NOW)

    # Prove the old session really was revoked inside the transaction before
    # the replacement failed -- so it is the rollback that restores it.
    real_create_session = db.create_session
    revoked_inside = []

    def create_session(conn, **kwargs):
        row = conn.execute("SELECT revoked_at FROM auth_session WHERE id = ?", (old.identity.session_id,)).fetchone()
        revoked_inside.append(row["revoked_at"])
        return real_create_session(conn, **kwargs)

    monkeypatch.setattr(db, "create_session", create_session)
    with pytest.raises(expected), db.transaction(db_path) as conn:
        auth.create_authenticated_session(conn, target_id, now=NOW + timedelta(minutes=1), replacing_token=old.token)
    monkeypatch.setattr(db, "create_session", real_create_session)

    assert revoked_inside == [db._timestamp(NOW + timedelta(minutes=1))]
    row = _session_row(db_path, old.identity.session_id)
    assert row["revoked_at"] is None and row["last_seen_at"] == db._timestamp(NOW)
    with db.transaction(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM auth_session").fetchone()[0] == 1  # no replacement persisted
    assert _resolve(db_path, old.token, now=NOW + timedelta(minutes=2)) == old.identity


@pytest.mark.parametrize("presented", ["not-a-token", None, ""])
def test_rotation_ignores_a_malformed_presented_token(db_path, account, presented):
    issued = _issue(db_path, account["id"], replacing_token=presented)
    assert _resolve(db_path, issued.token, now=NOW + timedelta(minutes=1)) == issued.identity


def test_revoke_all_sessions(db_path, account):
    other = _signup(db_path, phone="9811111111")["account"]
    mine = [_issue(db_path, account["id"]) for _ in range(3)]
    theirs = _issue(db_path, other["id"])
    with db.transaction(db_path) as conn:
        assert auth.revoke_all_sessions(conn, account["id"], now=NOW + timedelta(minutes=1)) == 3
    assert all(_resolve(db_path, issued.token, now=NOW + timedelta(minutes=2)) is None for issued in mine)
    assert _resolve(db_path, theirs.token, now=NOW + timedelta(minutes=2)) == theirs.identity


def test_purge_uses_the_same_boundaries_as_resolution(db_path, account):
    now = NOW + timedelta(days=20)
    keep_idle_edge = _issue(db_path, account["id"], now=now - auth.SESSION_IDLE_TIMEOUT)    # last seen exactly at cutoff
    drop_idle = _issue(db_path, account["id"], now=now - auth.SESSION_IDLE_TIMEOUT - TICK)
    drop_expired = _issue(db_path, account["id"], now=now - auth.SESSION_LIFETIME)          # expires exactly now
    _set(db_path, "auth_session", drop_expired.identity.session_id, last_seen_at=db._timestamp(now - timedelta(hours=1)))
    revoked = _issue(db_path, account["id"], now=now - timedelta(hours=1))
    with db.transaction(db_path) as conn:
        auth.revoke_session_token(conn, revoked.token, now=now - timedelta(minutes=1))
        assert auth.purge_stale_sessions(conn, now=now) == 3
        remaining = [row["id"] for row in conn.execute("SELECT id FROM auth_session")]
    assert remaining == [keep_idle_edge.identity.session_id]
    for issued, valid in ((keep_idle_edge, True), (drop_idle, False), (drop_expired, False), (revoked, False)):
        assert (_resolve(db_path, issued.token, now=now) is not None) is valid


# ---------------------------------------------------------------------------
# Times, failures and representations
# ---------------------------------------------------------------------------

NAIVE = datetime(2026, 10, 11, 12, 0)


@pytest.mark.parametrize("call", [
    lambda conn, token, account_id: auth.resolve_session(conn, token, now=NAIVE),
    lambda conn, token, account_id: auth.create_authenticated_session(conn, account_id, now=NAIVE),
    lambda conn, token, account_id: auth.create_authenticated_session(conn, account_id, now=NAIVE, replacing_token=token),
    lambda conn, token, account_id: auth.revoke_session_token(conn, token, now=NAIVE),
    lambda conn, token, account_id: auth.revoke_all_sessions(conn, account_id, now=NAIVE),
    lambda conn, token, account_id: auth.purge_stale_sessions(conn, now=NAIVE),
    lambda conn, token, account_id: auth.resolve_session(conn, token, now="2026-10-11T12:00:00+00:00"),
])
def test_invalid_times_fail_before_any_write(db_path, account, call):
    issued = _issue(db_path, account["id"])
    before = _database_text(db_path)
    with db.transaction(db_path) as conn, pytest.raises(ValueError, match="timezone-aware"):
        call(conn, issued.token, account["id"])
    assert _database_text(db_path) == before


@pytest.mark.parametrize("function", [
    "resolve_session", "revoke_session_token", "create_authenticated_session", "purge_stale_sessions",
    "revoke_all_sessions",
])
def test_time_is_never_implicit(function):
    parameter = inspect.signature(getattr(auth, function)).parameters["now"]
    assert parameter.kind is parameter.KEYWORD_ONLY and parameter.default is parameter.empty


def test_utc_now_is_aware_utc():
    assert auth.utc_now().utcoffset() == timedelta(0)


def test_a_database_failure_is_not_anonymous(db_path, account):
    issued = _issue(db_path, account["id"])
    with db.transaction(db_path) as conn:
        conn.execute("DROP TABLE auth_session")
    with pytest.raises(sqlite3.OperationalError):
        _resolve(db_path, issued.token, now=NOW + timedelta(minutes=1))


def test_a_failing_connection_propagates(account):
    class BrokenConnection:
        in_transaction = True

        def execute(self, *args, **kwargs):
            raise sqlite3.DatabaseError("disk I/O error")

    with pytest.raises(sqlite3.DatabaseError):
        auth.resolve_session(BrokenConnection(), auth.generate_session_token(), now=NOW)
    with pytest.raises(sqlite3.DatabaseError):
        auth.revoke_session_token(BrokenConnection(), auth.generate_session_token(), now=NOW)


def test_a_failed_last_seen_write_propagates(db_path, account, monkeypatch):
    issued = _issue(db_path, account["id"])

    def broken_touch(conn, session_id, *, now, idle_cutoff):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(db, "touch_session", broken_touch)
    with pytest.raises(sqlite3.OperationalError):
        _resolve(db_path, issued.token, now=NOW + timedelta(minutes=10))


def test_public_representations_carry_no_secrets(db_path, account):
    issued = _issue(db_path, account["id"])
    identity = _resolve(db_path, issued.token, now=NOW + timedelta(minutes=10))
    assert [f.name for f in dataclasses.fields(auth.Identity)] == [
        "account_id", "role", "customer_id", "worker_id", "session_id", "session_expires_at",
    ]
    secrets_ = {
        issued.token, auth.hash_session_token(issued.token), account["password_hash"], account["login_phone"], PASSWORD,
    }
    for shown in (repr(identity), repr(issued), str(dataclasses.asdict(identity)), repr(issued.identity)):
        assert not any(secret in shown for secret in secrets_), shown
    assert issued.token not in repr(issued)
