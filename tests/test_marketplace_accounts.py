"""
Accounts and sessions in the marketplace data layer (marketplace/db.py,
marketplace/validation.py), against a temporary SQLite file -- never the
developer's instance/marketplace.db. No hashing or HTTP here: the data
layer stores whatever password hash and token SHA-256 it is given.
"""

import sqlite3
import threading
from datetime import date, datetime, timedelta, timezone

import pytest

from marketplace import db
from marketplace.db import Conflict, NotFound, ValidationError
from marketplace.validation import (
    PASSWORD_MAX_LENGTH, PASSWORD_MIN_LENGTH, canonical_login_phone, normalize_login_phone, require_phone,
    require_role, validate_password,
)

HASH = "scrypt:32768:8:1$salt$0123456789abcdef"  # opaque to the data layer
TOKEN_SHA256 = "a" * 64
NOW = datetime(2026, 10, 11, 12, 0, tzinfo=timezone.utc)
IDLE = timedelta(hours=72)
TICK = timedelta(microseconds=1)
CUSTOMER_PROFILE = {"name": "Asha", "zone_id": "jayanagar"}
WORKER_PROFILE = {
    "name": "Ravi", "zone_id": "jayanagar", "service_radius_km": 8, "category_id": "plumbing",
    "years_experience": 6, "price": 400,
}


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "marketplace.db"
    db.init_db(path)
    return path


def _signup(db_path, *, role="customer", phone="9800000000", password_hash=HASH, profile=None):
    if profile is None:
        profile = CUSTOMER_PROFILE if role == "customer" else WORKER_PROFILE
    with db.transaction(db_path, immediate=True) as conn:
        return db.create_account_with_profile(
            conn, role=role, phone=phone, password_hash=password_hash,
            profile=dict(profile) if isinstance(profile, dict) else profile,
        )


def _counts(db_path) -> dict:
    with db.transaction(db_path) as conn:
        return {
            table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("customer", "worker", "worker_skill", "account", "auth_session")
        }


@pytest.fixture
def account(db_path):
    return _signup(db_path)["account"]


def _session(db_path, account_id, *, token=TOKEN_SHA256, now=NOW, expires_at=None):
    with db.transaction(db_path) as conn:
        return db.create_session(
            conn, account_id=account_id, token_sha256=token, expires_at=expires_at or now + timedelta(days=14), now=now,
        )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("raw", "canonical"), [
    ("9800000000", "9800000000"),
    ("98000 00000", "9800000000"),
    ("98000-00000", "9800000000"),
    ("  98000 000-00 ", "9800000000"),
    ("+91 98000 00000", "+919800000000"),
    ("+919800000000", "+919800000000"),
])
def test_login_phones_are_normalized(raw, canonical):
    assert canonical_login_phone(raw) == canonical
    assert normalize_login_phone(raw) == canonical


def test_no_country_code_is_inferred():
    assert canonical_login_phone("+919800000000") != canonical_login_phone("9800000000")


@pytest.mark.parametrize("raw", [None, 9800000000, "", "   ", "12345", "98000a00000", "++919800000000", "9" * 16, "98000_00000"])
def test_invalid_login_phones(raw):
    assert canonical_login_phone(raw) is None
    with pytest.raises(ValidationError):
        normalize_login_phone(raw)


@pytest.mark.parametrize("raw", [
    "\uff19\uff18\uff10\uff10\uff10\uff10\uff10\uff10\uff10\uff10",   # fullwidth 9800000000
    "+\uff19\uff11 \uff19\uff18\uff10\uff10\uff10 \uff10\uff10\uff10\uff10\uff10",
    "\u096f\u096e\u0966\u0966\u0966\u0966\u0966\u0966\u0966\u0966",   # Devanagari 9800000000
    "\u096f\u096e\u0966\u0966\u0966-\u0966\u0966\u0966\u0966\u0966",
    "98000\u0966\u0966\u0966\u0966\u0966",                                       # mixed scripts
])
def test_non_ascii_digits_are_not_phone_digits(raw):
    assert canonical_login_phone(raw) is None
    with pytest.raises(ValidationError):
        require_phone(raw)
    with pytest.raises(ValidationError):
        normalize_login_phone(raw)


def test_ascii_phones_still_validate_and_normalize():
    require_phone("+91 98000-00000")
    assert canonical_login_phone("+91 98000-00000") == "+919800000000"


@pytest.mark.parametrize("length", [PASSWORD_MIN_LENGTH, PASSWORD_MAX_LENGTH])
def test_password_length_bounds_are_inclusive(length):
    validate_password("p" * length)


@pytest.mark.parametrize("password", [
    "p" * (PASSWORD_MIN_LENGTH - 1), "p" * (PASSWORD_MAX_LENGTH + 1), "", None, 123456789012, ["p" * 12],
    "p" * 11 + "\ud800",
])
def test_invalid_passwords_are_rejected_without_echoing_them(password):
    with pytest.raises(ValidationError) as error:
        validate_password(password)
    if isinstance(password, str) and password:
        assert password not in str(error.value)


def test_passwords_are_not_trimmed_or_composition_checked():
    validate_password(" " * PASSWORD_MIN_LENGTH)
    validate_password("é" * PASSWORD_MIN_LENGTH)  # characters, not bytes


@pytest.mark.parametrize("role", ["customer", "worker"])
def test_known_roles(role):
    require_role(role)


@pytest.mark.parametrize("role", ["admin", "Customer", "", None])
def test_unknown_roles(role):
    with pytest.raises(ValidationError):
        require_role(role)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

def test_schema_creates_the_account_and_session_tables(db_path):
    with db.transaction(db_path) as conn:
        tables = {row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        indexes = {row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
        assert {"account", "auth_session"} <= tables
        assert "auth_session_account_idx" in indexes
        account_refs = {tuple(row)[2:5] for row in conn.execute("PRAGMA foreign_key_list(account)")}
        assert account_refs == {("customer", "customer_id", "id"), ("worker", "worker_id", "id")}
        session_refs = [tuple(row)[2:5] for row in conn.execute("PRAGMA foreign_key_list(auth_session)")]
        assert session_refs == [("account", "account_id", "id")]


def test_existing_database_gains_the_tables_and_its_profiles_stay_account_less(db_path):
    with db.transaction(db_path) as conn:
        customer = db.create_customer(conn, name="Asha", phone="9800000000", zone_id="koramangala")
        worker = db.create_worker(conn, **{**WORKER_PROFILE, "phone": "9800000001"})
        # Reproduce a database created before accounts existed.
        conn.execute("DROP TABLE auth_session")
        conn.execute("DROP TABLE account")

    db.init_db(db_path)
    db.init_db(db_path)

    with db.transaction(db_path) as conn:
        assert db.get_customer(conn, customer["id"]) == customer
        assert db.get_worker(conn, worker["id"]) == worker
        assert db.get_account_for_profile(conn, "customer", customer["id"]) is None
        assert db.get_account_for_profile(conn, "worker", worker["id"]) is None
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    assert _counts(db_path)["account"] == 0


@pytest.mark.parametrize(("role", "customer", "worker"), [
    ("customer", False, True),   # wrong profile for the role
    ("customer", False, False),  # no profile
    ("worker", True, False),
    ("customer", True, True),    # two profiles
    ("admin", True, False),
])
def test_schema_requires_exactly_one_profile_of_the_accounts_role(db_path, role, customer, worker):
    with db.transaction(db_path) as conn:
        customer_id = db.create_customer(conn, name="Asha", phone="9800000000", zone_id="jayanagar")["id"]
        worker_id = db.create_worker(conn, **{**WORKER_PROFILE, "phone": "9800000001"})["id"]
    with pytest.raises(sqlite3.IntegrityError), db.transaction(db_path) as conn:
        conn.execute(
            """INSERT INTO account (id, role, login_phone, password_hash, customer_id, worker_id, created_at, updated_at)
               VALUES ('a', ?, '9800000002', 'h', ?, ?, 't', 't')""",
            (role, customer_id if customer else None, worker_id if worker else None),
        )


# ---------------------------------------------------------------------------
# Account creation
# ---------------------------------------------------------------------------

def test_customer_signup_creates_the_account_and_a_new_profile(db_path):
    result = _signup(db_path, phone="98000 00000")
    account, profile = result["account"], result["profile"]
    assert account["role"] == "customer" and account["login_phone"] == "9800000000"
    assert account["customer_id"] == profile["id"] and account["worker_id"] is None
    assert account["password_hash"] == HASH and account["disabled_at"] is None
    assert account["created_at"] == account["updated_at"]
    assert profile["phone"] == "9800000000" and profile["name"] == "Asha"
    with db.transaction(db_path) as conn:
        assert db.get_customer(conn, profile["id"]) == profile
        assert db.get_account(conn, account["id"]) == account
        assert db.get_account_for_profile(conn, "customer", profile["id"]) == account


def test_worker_signup_creates_an_unverified_worker_profile(db_path):
    profile = {**WORKER_PROFILE, "bio": "Pipes.", "skills": ["plumbing_leak_repair"], "availability": "unavailable"}
    result = _signup(db_path, role="worker", phone="+91 98111-11111", profile=profile)
    account, worker = result["account"], result["profile"]
    assert account["role"] == "worker" and account["worker_id"] == worker["id"] and account["customer_id"] is None
    assert account["login_phone"] == worker["phone"] == "+919811111111"
    assert worker["verification_status"] == "unverified"
    assert worker["skills"] == ["plumbing_leak_repair"] and worker["availability"] == "unavailable"


def test_signup_needs_the_callers_immediate_transaction(db_path):
    with db.transaction(db_path) as conn, pytest.raises(RuntimeError, match="immediate"):
        db.create_account_with_profile(conn, role="customer", phone="9800000000", password_hash=HASH, profile=CUSTOMER_PROFILE)


@pytest.mark.parametrize(("role", "second_phone"), [
    ("customer", "9800000000"), ("customer", "98000 00000"), ("customer", " 98000-00000 "), ("worker", "9800000000"),
])
def test_a_registered_phone_is_a_conflict_for_either_role(db_path, account, role, second_phone):
    before = _counts(db_path)
    with pytest.raises(Conflict) as error:
        _signup(db_path, role=role, phone=second_phone)
    assert error.value.code == "phone_already_registered"
    assert _counts(db_path) == before


@pytest.mark.parametrize(("role", "field", "value"), [
    ("customer", "phone", "9800000009"),
    ("customer", "id", "c1"),
    ("customer", "customer_id", "c1"),
    ("customer", "created_at", "2026-01-01"),
    ("customer", "bio", "hi"),  # a worker field
    ("worker", "verification_status", "verified"),
    ("worker", "verification_status", "unverified"),
    ("worker", "worker_id", "w1"),
    ("worker", "id", "w1"),
    ("worker", "phone", "9800000009"),
    ("worker", "account_id", "a1"),
    ("worker", "disabled_at", "2026-01-01"),
])
def test_signup_rejects_fields_the_caller_may_not_set(db_path, role, field, value):
    base = CUSTOMER_PROFILE if role == "customer" else WORKER_PROFILE
    with pytest.raises(ValidationError, match=field):
        _signup(db_path, role=role, profile={**base, field: value})
    assert _counts(db_path) == {"customer": 0, "worker": 0, "worker_skill": 0, "account": 0, "auth_session": 0}


@pytest.mark.parametrize(("role", "field"), [("customer", "name"), ("customer", "zone_id"), ("worker", "price"), ("worker", "category_id")])
def test_signup_rejects_missing_profile_fields(db_path, role, field):
    base = dict(CUSTOMER_PROFILE if role == "customer" else WORKER_PROFILE)
    base.pop(field)
    with pytest.raises(ValidationError, match=field):
        _signup(db_path, role=role, profile=base)
    assert _counts(db_path)["account"] == 0


@pytest.mark.parametrize("overrides", [
    {"role": "admin"}, {"role": None}, {"phone": "12345"}, {"phone": None}, {"password_hash": ""},
    {"password_hash": None}, {"profile": ["Asha"]},
])
def test_signup_rejects_invalid_account_fields(db_path, overrides):
    with pytest.raises(ValidationError):
        _signup(db_path, **overrides)
    assert _counts(db_path) == {"customer": 0, "worker": 0, "worker_skill": 0, "account": 0, "auth_session": 0}


@pytest.mark.parametrize(("role", "profile"), [
    ("customer", {**CUSTOMER_PROFILE, "name": "a" * 101}),
    ("customer", {**CUSTOMER_PROFILE, "zone_id": "atlantis"}),
    ("worker", {**WORKER_PROFILE, "price": 0}),
    ("worker", {**WORKER_PROFILE, "service_radius_km": 51}),
    ("worker", {**WORKER_PROFILE, "skills": ["not_a_skill"]}),
])
def test_an_invalid_profile_writes_neither_profile_nor_account(db_path, role, profile):
    with pytest.raises(ValidationError):
        _signup(db_path, role=role, profile=profile)
    assert _counts(db_path) == {"customer": 0, "worker": 0, "worker_skill": 0, "account": 0, "auth_session": 0}


def test_a_failed_account_insert_rolls_back_the_new_profile(db_path, account, monkeypatch):
    # The registration check is bypassed, as if another signup committed the
    # phone after it ran: the UNIQUE constraint must still refuse, as a
    # Conflict, with the just-created worker profile and skills undone.
    monkeypatch.setattr(db, "get_account_by_login_phone", lambda conn, phone: None)
    before = _counts(db_path)
    with pytest.raises(Conflict) as error:
        _signup(db_path, role="worker", profile={**WORKER_PROFILE, "skills": ["plumbing_leak_repair"]})
    assert error.value.code == "phone_already_registered"
    assert _counts(db_path) == before


def test_other_integrity_errors_are_not_disguised_as_conflicts(db_path, monkeypatch):
    real_create = db.create_customer

    def create_then_break(conn, **fields):
        created = real_create(conn, **fields)
        conn.execute("INSERT INTO worker_skill (worker_id, skill_id) VALUES ('no-such-worker', 'x')")
        return created

    monkeypatch.setattr(db, "create_customer", create_then_break)
    with pytest.raises(sqlite3.IntegrityError):
        _signup(db_path)
    assert _counts(db_path)["customer"] == 0


@pytest.mark.parametrize("role", ["customer", "worker"])
def test_a_rolled_back_caller_transaction_leaves_no_account_or_profile(db_path, role):
    profile = CUSTOMER_PROFILE if role == "customer" else {**WORKER_PROFILE, "skills": ["plumbing_leak_repair"]}
    with pytest.raises(RuntimeError, match="caller failed after signup"):
        with db.transaction(db_path, immediate=True) as conn:
            created = db.create_account_with_profile(
                conn, role=role, phone="9800000000", password_hash=HASH, profile=dict(profile),
            )
            assert db.get_account(conn, created["account"]["id"]) is not None  # visible inside the transaction
            raise RuntimeError("caller failed after signup")
    assert _counts(db_path) == {"customer": 0, "worker": 0, "worker_skill": 0, "account": 0, "auth_session": 0}


def test_signup_never_attaches_an_existing_profile(db_path):
    with db.transaction(db_path) as conn:
        existing = db.create_customer(conn, name="Asha", phone="9800000000", zone_id="jayanagar")
    result = _signup(db_path, phone="9800000000")
    assert result["profile"]["id"] != existing["id"]
    with db.transaction(db_path) as conn:
        assert db.get_account_for_profile(conn, "customer", existing["id"]) is None
        assert db.get_customer(conn, existing["id"]) == existing
    assert _counts(db_path)["customer"] == 2


def test_concurrent_signups_for_one_phone_create_one_account(db_path):
    barrier = threading.Barrier(2)
    outcomes = []

    def signup():
        barrier.wait()
        try:
            outcomes.append(_signup(db_path, phone="98000 00000")["account"]["id"])
        except Conflict as error:
            outcomes.append(error.code)

    threads = [threading.Thread(target=signup) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(outcomes) == 2 and outcomes.count("phone_already_registered") == 1
    assert _counts(db_path)["account"] == 1 and _counts(db_path)["customer"] == 1


def test_account_lookups(db_path, account):
    with db.transaction(db_path) as conn:
        assert db.get_account_by_login_phone(conn, "98000-00000") == account
        assert db.get_account_by_login_phone(conn, "9811111111") is None
        assert db.get_account_by_login_phone(conn, "not a phone") is None
        assert db.get_account_by_login_phone(conn, None) is None
        assert db.get_account(conn, "no-such-account") is None
        assert db.get_account_for_profile(conn, "worker", account["customer_id"]) is None
        with pytest.raises(ValidationError):
            db.get_account_for_profile(conn, "admin", account["customer_id"])


# ---------------------------------------------------------------------------
# Disabling
# ---------------------------------------------------------------------------

def test_disable_account_keeps_the_first_timestamp_and_revokes_sessions(db_path, account):
    _session(db_path, account["id"])
    _session(db_path, account["id"], token="b" * 64)
    with db.transaction(db_path) as conn:
        first = db.disable_account(conn, account["id"], now=NOW + timedelta(hours=1))
        again = db.disable_account(conn, account["id"], now=NOW + timedelta(hours=2))
        sessions = conn.execute("SELECT revoked_at FROM auth_session").fetchall()
    assert first["disabled_at"] == again["disabled_at"] == db._timestamp(NOW + timedelta(hours=1))
    assert again["updated_at"] == db._timestamp(NOW + timedelta(hours=2))
    assert [row["revoked_at"] for row in sessions] == [db._timestamp(NOW + timedelta(hours=1))] * 2


def test_disable_without_now_uses_one_moment_for_every_timestamp(db_path, account):
    _session(db_path, account["id"], token="a" * 64)
    _session(db_path, account["id"], token="b" * 64)
    with db.transaction(db_path) as conn:
        disabled = db.disable_account(conn, account["id"])
        revoked = [row["revoked_at"] for row in conn.execute("SELECT revoked_at FROM auth_session")]
    assert disabled["disabled_at"] is not None
    assert revoked == [disabled["disabled_at"]] * 2
    assert disabled["updated_at"] == disabled["disabled_at"]


def test_disable_rejects_a_naive_now_and_writes_nothing(db_path, account):
    with db.transaction(db_path) as conn:
        with pytest.raises(ValueError, match="timezone-aware"):
            db.disable_account(conn, account["id"], now=datetime(2026, 10, 11, 12, 0))
        assert db.get_account(conn, account["id"]) == account


def test_disable_unknown_account(db_path):
    with db.transaction(db_path) as conn, pytest.raises(NotFound):
        db.disable_account(conn, "no-such-account")


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

def test_create_and_read_a_session(db_path, account):
    session = _session(db_path, account["id"])
    assert session["token_sha256"] == TOKEN_SHA256 and session["revoked_at"] is None
    assert session["created_at"] == session["last_seen_at"] == "2026-10-11T12:00:00.000000+00:00"
    assert session["expires_at"] == "2026-10-25T12:00:00.000000+00:00"
    with db.transaction(db_path) as conn:
        assert db.get_session_by_token_hash(conn, TOKEN_SHA256) == session
        assert db.get_session_by_token_hash(conn, "b" * 64) is None
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(auth_session)")}
    assert columns == {"id", "account_id", "token_sha256", "created_at", "last_seen_at", "expires_at", "revoked_at"}


@pytest.mark.parametrize("token", ["A" * 64, "a" * 63, "a" * 65, "g" * 64, "", None, "raw-token-value"])
def test_sessions_only_store_a_sha256_hex_digest(db_path, account, token):
    with pytest.raises(ValidationError):
        _session(db_path, account["id"], token=token)
    assert _counts(db_path)["auth_session"] == 0


def test_a_session_must_expire_after_it_starts(db_path, account):
    with pytest.raises(ValidationError):
        _session(db_path, account["id"], expires_at=NOW)


def test_no_session_for_an_unknown_or_disabled_account(db_path, account):
    with pytest.raises(NotFound):
        _session(db_path, "no-such-account")
    with db.transaction(db_path) as conn:
        db.disable_account(conn, account["id"], now=NOW)
    with pytest.raises(Conflict) as error:
        _session(db_path, account["id"])
    assert error.value.code == "account_disabled"


def test_a_token_hash_cannot_be_reused(db_path, account):
    _session(db_path, account["id"])
    with pytest.raises(Conflict) as error:
        _session(db_path, account["id"])
    assert error.value.code == "session_token_conflict"
    assert _counts(db_path)["auth_session"] == 1


NAIVE_NOW = datetime(2026, 10, 11, 12, 0)


@pytest.mark.parametrize(("now", "expires_at", "named"), [
    (NOW, NAIVE_NOW + timedelta(days=14), "expires_at"),                 # aware now, naive expiry
    (NAIVE_NOW, NOW + timedelta(days=14), "now"),                        # naive now, aware expiry
    (NAIVE_NOW, NAIVE_NOW + timedelta(days=14), "now"),                  # both naive
    ("2026-10-11T12:00:00+00:00", NOW + timedelta(days=14), "now"),      # not a datetime
    (NOW, "2026-10-25T12:00:00+00:00", "expires_at"),
    (NOW, date(2026, 10, 25), "expires_at"),                             # a date is not a datetime
    (NOW, None, "expires_at"),
])
def test_session_times_must_be_aware_datetimes_and_nothing_is_written(db_path, account, now, expires_at, named):
    with db.transaction(db_path) as conn:
        with pytest.raises(ValueError, match=f"{named} must be a timezone-aware datetime"):
            db.create_session(conn, account_id=account["id"], token_sha256=TOKEN_SHA256, expires_at=expires_at, now=now)
    assert _counts(db_path)["auth_session"] == 0


def test_session_times_in_other_time_zones_are_stored_as_utc(db_path, account):
    ist = timezone(timedelta(hours=5, minutes=30))
    eastern = timezone(timedelta(hours=-5))
    session = _session(
        db_path, account["id"], now=datetime(2026, 10, 11, 17, 30, tzinfo=ist),  # 12:00 UTC
        expires_at=datetime(2026, 10, 25, 7, 0, 0, 250, tzinfo=eastern),          # 12:00:00.000250 UTC
    )
    assert session["created_at"] == session["last_seen_at"] == "2026-10-11T12:00:00.000000+00:00"
    assert session["expires_at"] == "2026-10-25T12:00:00.000250+00:00"
    with db.transaction(db_path) as conn:
        assert db.get_session_by_token_hash(conn, TOKEN_SHA256) == session


def test_expiry_is_compared_as_an_instant_across_time_zones(db_path, account):
    # 17:30 IST is the same instant as 12:00 UTC: not after it.
    same_instant = datetime(2026, 10, 11, 17, 30, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    with pytest.raises(ValidationError, match="expire after"):
        _session(db_path, account["id"], now=NOW, expires_at=same_instant)


def test_touch_and_revoke(db_path, account):
    session = _session(db_path, account["id"])
    later = NOW + timedelta(minutes=10)
    with db.transaction(db_path) as conn:
        assert db.touch_session(conn, session["id"], now=later, idle_cutoff=later - IDLE)
        assert db.get_session_by_token_hash(conn, TOKEN_SHA256)["last_seen_at"] == db._timestamp(later)
        assert db.revoke_session(conn, session["id"], now=later)
        assert not db.revoke_session(conn, session["id"], now=later + timedelta(minutes=1))  # already revoked
        assert not db.touch_session(conn, session["id"], now=later + timedelta(minutes=2), idle_cutoff=later - IDLE)
        assert db.get_session_by_token_hash(conn, TOKEN_SHA256)["revoked_at"] == db._timestamp(later)
        assert not db.revoke_session(conn, "no-such-session")


def test_revoke_account_sessions_only_touches_that_accounts_live_sessions(db_path, account):
    other = _signup(db_path, phone="9811111111")["account"]
    first = _session(db_path, account["id"], token="a" * 64)
    _session(db_path, account["id"], token="b" * 64)
    _session(db_path, other["id"], token="c" * 64)
    with db.transaction(db_path) as conn:
        db.revoke_session(conn, first["id"], now=NOW)
        assert db.revoke_account_sessions(conn, account["id"], now=NOW + timedelta(hours=1)) == 1
        rows = {row["token_sha256"][0]: row["revoked_at"] for row in conn.execute("SELECT * FROM auth_session")}
    assert rows == {"a": db._timestamp(NOW), "b": db._timestamp(NOW + timedelta(hours=1)), "c": None}


def test_delete_stale_sessions(db_path, account):
    live = _session(db_path, account["id"], token="a" * 64)
    revoked = _session(db_path, account["id"], token="b" * 64)
    _session(db_path, account["id"], token="c" * 64, expires_at=NOW + timedelta(hours=1))  # expires
    _session(db_path, account["id"], token="d" * 64, now=NOW - timedelta(days=4))         # idle
    with db.transaction(db_path) as conn:
        db.revoke_session(conn, revoked["id"], now=NOW)
        deleted = db.delete_stale_sessions(conn, now=NOW + timedelta(hours=2), idle_cutoff=NOW - timedelta(days=3))
        remaining = [row["id"] for row in conn.execute("SELECT id FROM auth_session")]
    assert deleted == 3
    assert remaining == [live["id"]]


# ---------------------------------------------------------------------------
# touch_session refuses sessions that are no longer valid, with exactly
# delete_stale_sessions' boundaries
# ---------------------------------------------------------------------------

def _last_seen(db_path, token=TOKEN_SHA256) -> str:
    with db.transaction(db_path) as conn:
        return db.get_session_by_token_hash(conn, token)["last_seen_at"]


@pytest.mark.parametrize(("label", "now", "idle_cutoff", "live"), [
    ("valid", NOW + timedelta(hours=1), NOW + timedelta(hours=1) - IDLE, True),
    ("just before expiry", NOW + timedelta(hours=2) - TICK, NOW - IDLE, True),
    ("exactly expired", NOW + timedelta(hours=2), NOW - IDLE, False),
    ("past expiry", NOW + timedelta(hours=3), NOW - IDLE, False),
    ("exactly at the idle cutoff", NOW + timedelta(hours=1), NOW, True),
    ("just beyond the idle cutoff", NOW + timedelta(hours=1), NOW + TICK, False),
])
def test_touch_session_matches_the_stale_session_boundaries(db_path, account, label, now, idle_cutoff, live):
    session = _session(db_path, account["id"], expires_at=NOW + timedelta(hours=2))  # last seen at NOW
    with db.transaction(db_path) as conn:
        assert db.touch_session(conn, session["id"], now=now, idle_cutoff=idle_cutoff) is live, label
    assert _last_seen(db_path) == db._timestamp(now if live else NOW), label
    # The same session at the same moment: kept exactly when touch accepted it.
    with db.transaction(db_path) as conn:
        conn.execute("UPDATE auth_session SET last_seen_at = ? WHERE id = ?", (db._timestamp(NOW), session["id"]))
        deleted = db.delete_stale_sessions(conn, now=now, idle_cutoff=idle_cutoff)
    assert deleted == (0 if live else 1), label


def test_touch_session_refuses_revoked_and_unknown_sessions(db_path, account):
    session = _session(db_path, account["id"])
    with db.transaction(db_path) as conn:
        db.revoke_session(conn, session["id"], now=NOW)
        assert not db.touch_session(conn, session["id"], now=NOW + timedelta(hours=1), idle_cutoff=NOW - IDLE)
        assert not db.touch_session(conn, "no-such-session", now=NOW + timedelta(hours=1), idle_cutoff=NOW - IDLE)
    assert _last_seen(db_path) == db._timestamp(NOW)


def test_an_idle_session_stays_idle_after_a_refused_touch(db_path, account):
    session = _session(db_path, account["id"])
    later = NOW + IDLE + timedelta(hours=1)
    with db.transaction(db_path) as conn:
        assert not db.touch_session(conn, session["id"], now=later, idle_cutoff=later - IDLE)
        # Retrying cannot revive it either: last_seen_at did not move.
        assert not db.touch_session(conn, session["id"], now=later + TICK, idle_cutoff=later + TICK - IDLE)
    assert _last_seen(db_path) == db._timestamp(NOW)


@pytest.mark.parametrize(("now", "idle_cutoff", "named"), [
    (NAIVE_NOW, NOW - IDLE, "now"), (NOW, NAIVE_NOW - IDLE, "idle_cutoff"), (None, NOW - IDLE, "now"),
])
def test_touch_session_needs_explicit_aware_times(db_path, account, now, idle_cutoff, named):
    session = _session(db_path, account["id"])
    with db.transaction(db_path) as conn, pytest.raises(ValueError, match=f"{named} must be a timezone-aware datetime"):
        db.touch_session(conn, session["id"], now=now, idle_cutoff=idle_cutoff)
    assert _last_seen(db_path) == db._timestamp(NOW)
