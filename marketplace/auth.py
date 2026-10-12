"""
marketplace/auth.py

The marketplace's authentication core (docs/marketplace.md,
"Authentication"): password hashing, session tokens, and resolving a
presented token to the account behind it. No Flask here -- request
handling, cookies and CSRF checks build on these functions.

    from marketplace import auth, db
    password_hash = auth.hash_password(password)          # before any write lock
    with db.transaction(immediate=True) as conn:
        created = db.create_account_with_profile(conn, role=..., phone=..., password_hash=password_hash, profile=...)
        issued = auth.create_authenticated_session(conn, created["account"]["id"], now=auth.utc_now())
    # issued.token goes to the client exactly once; only its SHA-256 is stored.

    with db.transaction() as conn:
        identity = auth.resolve_session(conn, token, now=auth.utc_now())   # None: not signed in

Every function that depends on the time takes an explicit, timezone-aware
`now`: nothing here reads the clock except utc_now(). Database errors are
never caught: a failed lookup propagates, it never reads as "anonymous".

Callers own the transaction (marketplace/db.py conventions); nothing here
commits.
"""

from __future__ import annotations

import hashlib
import re
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import cache

from werkzeug.security import check_password_hash, generate_password_hash

from marketplace import db
from marketplace.validation import PASSWORD_MAX_LENGTH, validate_password

# Werkzeug's default and recommended method (scrypt:32768:8:1). Tests may
# monkeypatch a cheap pbkdf2 method; production code never changes it.
PASSWORD_HASH_METHOD = "scrypt"

SESSION_LIFETIME = timedelta(days=14)              # absolute: expires_at = created + 14 days
SESSION_IDLE_TIMEOUT = timedelta(hours=72)         # idle when last_seen_at < now - 72 hours
LAST_SEEN_UPDATE_INTERVAL = timedelta(minutes=5)   # last_seen_at is written at most this often
MAX_LIVE_SESSIONS = 10                             # per account: signing in revokes the oldest beyond it

# secrets.token_urlsafe(32): 32 random bytes, unpadded base64url -- always
# exactly 43 characters of [A-Za-z0-9_-].
SESSION_TOKEN_BYTES = 32
_SESSION_TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")


@dataclass(frozen=True)
class Identity:
    """Who a valid session belongs to. Never carries the token, its digest,
    the password hash or the login phone."""

    account_id: str
    role: str
    customer_id: str | None
    worker_id: str | None
    session_id: str
    session_expires_at: datetime


@dataclass(frozen=True)
class IssuedSession:
    """A newly created session: the raw token (to hand to the client once,
    and never stored or logged -- it is left out of repr) and its identity."""

    token: str = field(repr=False)
    identity: Identity


def utc_now() -> datetime:
    """The current time, for callers to pass as `now`."""
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Passwords
# ---------------------------------------------------------------------------

def hash_password(password: str) -> str:
    """A Werkzeug hash of a valid password (marketplace.validation:
    12-128 characters, never trimmed). Deliberately slow: call it before
    opening a write transaction, never while holding the database lock."""
    validate_password(password)
    return generate_password_hash(password, method=PASSWORD_HASH_METHOD)


def verify_password(password_hash, password) -> bool:
    """Whether `password` matches the stored hash. False -- without hashing --
    for a non-string or over-long password (the length limit also bounds the
    work an attacker can make one check cost) and for a stored value that is
    not a supported hash within the cost ceilings
    (db.is_supported_password_hash), so a corrupted row can neither raise nor
    cost excessive work. A ValueError from Werkzeug/hashlib for a hash it
    still cannot use is False too; nothing else is caught, and no error
    carries the password or the hash."""
    if not isinstance(password, str) or len(password) > PASSWORD_MAX_LENGTH:
        return False
    if not db.is_supported_password_hash(password_hash):
        return False
    try:
        return check_password_hash(password_hash, password)
    except ValueError:  # includes hashlib's UnsupportedDigestmodError
        return False


@cache
def _dummy_password_hash(method: str) -> str:
    return generate_password_hash(secrets.token_urlsafe(32), method=method)


def verify_dummy_password(password) -> bool:
    """For a login whose phone has no account: do the same hash work as
    verify_password, so the response time does not reveal which phones are
    registered. Always False."""
    verify_password(_dummy_password_hash(PASSWORD_HASH_METHOD), password)
    return False


# ---------------------------------------------------------------------------
# Session tokens
# ---------------------------------------------------------------------------

def generate_session_token() -> str:
    """A new bearer token: 32 bytes from the operating system's CSPRNG."""
    return secrets.token_urlsafe(SESSION_TOKEN_BYTES)


def hash_session_token(token: str) -> str:
    """The SHA-256 (lowercase hex) stored for a token. ValueError for a value
    that is not a well-formed token."""
    if not is_well_formed_token(token):
        raise ValueError("not a well-formed session token")
    return hashlib.sha256(token.encode("ascii")).hexdigest()


def is_well_formed_token(token) -> bool:
    return isinstance(token, str) and _SESSION_TOKEN.fullmatch(token) is not None


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

def _identity(row: dict) -> Identity:
    return Identity(
        account_id=row["account_id"], role=row["role"], customer_id=row["customer_id"], worker_id=row["worker_id"],
        session_id=row["session_id"], session_expires_at=datetime.fromisoformat(row["expires_at"]),
    )


def create_authenticated_session(
    conn, account_id: str, *, now: datetime, replacing_token: str | None = None,
) -> IssuedSession:
    """Sign an account in: a new session expiring SESSION_LIFETIME after
    `now`. `replacing_token` -- the token the client already presented, if
    any -- is revoked first (rotation: signing in never keeps an old
    session). An account keeps at most MAX_LIVE_SESSIONS live sessions: the
    oldest beyond that are revoked in the same transaction. Raises
    db.NotFound for an unknown account and db.Conflict("account_disabled")
    for a disabled one."""
    now = db._aware("now", now)
    if replacing_token is not None:
        revoke_session_token(conn, replacing_token, now=now)
    token = generate_session_token()
    digest = hash_session_token(token)
    db.create_session(conn, account_id=account_id, token_sha256=digest, expires_at=now + SESSION_LIFETIME, now=now)
    db.revoke_excess_sessions(conn, account_id, keep=MAX_LIVE_SESSIONS, now=now, idle_cutoff=now - SESSION_IDLE_TIMEOUT)
    return IssuedSession(token=token, identity=_identity(db.get_session_with_account(conn, digest)))


def resolve_session(conn, token, *, now: datetime) -> Identity | None:
    """The identity behind a presented token at `now`, or None when it is not
    signed in: a malformed token (rejected without any database access), an
    unknown or revoked session, an expired one (expires_at <= now), an idle
    one (last_seen_at < now - SESSION_IDLE_TIMEOUT) or a disabled account.

    last_seen_at is written only when at least LAST_SEEN_UPDATE_INTERVAL has
    passed since it, and never backwards. The check reads the session and
    its account in one statement, and the write re-checks every condition
    (db.touch_session), so a session revoked or disabled in between is
    refused rather than refreshed. Database errors propagate."""
    now = db._aware("now", now)
    if not is_well_formed_token(token):
        return None
    row = db.get_session_with_account(conn, hash_session_token(token))
    if row is None or row["revoked_at"] is not None or row["disabled_at"] is not None:
        return None
    idle_cutoff = now - SESSION_IDLE_TIMEOUT
    # The same comparisons as db.touch_session / db.delete_stale_sessions,
    # on the same fixed-width UTC strings.
    if row["expires_at"] <= db._timestamp(now) or row["last_seen_at"] < db._timestamp(idle_cutoff):
        return None
    if now - datetime.fromisoformat(row["last_seen_at"]) >= LAST_SEEN_UPDATE_INTERVAL:
        if not db.touch_session(conn, row["session_id"], now=now, idle_cutoff=idle_cutoff):
            return None  # revoked, disabled or expired since the read above
    return _identity(row)


def revoke_session_token(conn, token, *, now: datetime) -> bool:
    """Sign a token out: revoke its session. False (and no database access
    for a malformed token) if there is nothing live to revoke -- signing out
    twice is not an error."""
    now = db._aware("now", now)
    if not is_well_formed_token(token):
        return False
    session = db.get_session_by_token_hash(conn, hash_session_token(token))
    return session is not None and db.revoke_session(conn, session["id"], now=now)


def revoke_all_sessions(conn, account_id: str, *, now: datetime) -> int:
    """Revoke every live session of an account (a password change, a
    disabled account); the number revoked."""
    return db.revoke_account_sessions(conn, account_id, now=db._aware("now", now))


def purge_stale_sessions(conn, *, now: datetime) -> int:
    """Delete every session that can never be valid again at `now`."""
    now = db._aware("now", now)
    return db.delete_stale_sessions(conn, now=now, idle_cutoff=now - SESSION_IDLE_TIMEOUT)
