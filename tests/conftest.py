"""
Shared pytest fixtures for the test suite.
"""

from pathlib import Path

import pytest


@pytest.fixture
def project_root() -> Path:
    """Absolute path to the repository root, for tests that check the real committed config files."""
    return Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _marketplace_db_outside_instance(tmp_path_factory, monkeypatch):
    """No test may open the developer's instance/marketplace.db: unless a test
    sets its own MARKETPLACE_DB_PATH, the marketplace uses a throwaway file."""
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(tmp_path_factory.getbasetemp() / "marketplace-default.db"))


@pytest.fixture(autouse=True)
def _fresh_marketplace_security_state():
    """Every test starts with empty process-local rate-limit windows,
    counts and cooldowns (marketplace/security.py), as a fresh server
    would, and leaves none behind. Research-only tests never load it."""
    import sys

    def reset():
        security = sys.modules.get("marketplace.security")
        if security is not None:
            security.reset_state()

    reset()
    yield
    reset()


def distinct_loopback_address() -> str:
    """A loopback client address (127.0.0.0/8) of its own, for a test user
    that should not share another's per-address signup/sign-in limits."""
    import uuid
    value = uuid.uuid4().int
    return f"127.{value % 254 + 1}.{(value >> 8) % 256}.{(value >> 16) % 254 + 1}"


def age_recommendation_sets(db_path, request_id: str, seconds: float = 31) -> None:
    """Move every stored recommendation set of a request `seconds` into the
    past, so the next POST .../recommendations is past the per-request
    cooldown (routes.RECOMMENDATION_COOLDOWN) without the test sleeping."""
    from datetime import datetime, timedelta

    from marketplace import db

    with db.transaction(db_path) as conn:
        rows = conn.execute("SELECT id, generated_at FROM recommendation_set WHERE request_id = ?", (request_id,))
        for set_id, generated_at in rows.fetchall():
            older = (datetime.fromisoformat(generated_at) - timedelta(seconds=seconds)).isoformat()
            conn.execute("UPDATE recommendation_set SET generated_at = ? WHERE id = ?", (older, set_id))


class _Accounts:
    """Signed-in marketplace accounts of one role for API tests, signed up
    through /auth/signup with a unique login phone and cheap password
    hashing (production keeps scrypt)."""

    role = ""
    profile_path = ""

    def __init__(self, monkeypatch):
        from marketplace import auth, routes  # only for the tests that ask for these fixtures
        monkeypatch.setattr(auth, "PASSWORD_HASH_METHOD", "pbkdf2:sha256:1")
        self._cookie = routes.SESSION_COOKIE
        self._tokens: dict[str, str] = {}

    def _sign_up(self, client, profile: dict) -> dict:
        import uuid
        self.sign_out(client)  # a signup would otherwise end the client's current session
        phone = f"9{uuid.uuid4().int % 10**9:09d}"
        # Each test account is its own user, from its own (loopback) address:
        # the per-address signup limit is tested separately.
        response = client.post("/api/marketplace/auth/signup", json={
            "role": self.role, "phone": phone, "password": "correct horse battery", **profile,
        }, environ_base={"REMOTE_ADDR": distinct_loopback_address()})
        assert response.status_code == 201, response.get_json()
        profile_id = response.get_json()["profile"]["id"]
        self._tokens[profile_id] = client.get_cookie(self._cookie).value
        full = client.get(f"/api/marketplace/{self.profile_path}/{profile_id}")
        assert full.status_code == 200, full.get_json()
        return full.get_json()

    def act_as(self, client, profile: dict):
        """`client`, now signed in as `profile`'s account (one signed up here)."""
        client.set_cookie(self._cookie, self._tokens[profile["id"]])
        return client

    def sign_out(self, client):
        """`client` with no session cookie (the session itself stays valid)."""
        client.delete_cookie(self._cookie)
        return client


class CustomerAccounts(_Accounts):
    """Signed-in marketplace customers. Customer-owned endpoints act only
    for the session's own customer, so a test customer is a real account.

        customer = customer_accounts.sign_up(client)        # client now acts as it
        customer_accounts.act_as(client, other_customer)    # switch the client's session
        customer_accounts.sign_out(client)                  # anonymous again
    """

    role, profile_path = "customer", "customers"

    def sign_up(self, client, name: str = "Asha", zone_id: str = "koramangala") -> dict:
        """A new customer account, signed in on `client`; returns the full
        customer profile (as GET /customers/<id> shows it to its owner)."""
        return self._sign_up(client, {"name": name, "zone_id": zone_id})


class WorkerAccounts(_Accounts):
    """Signed-in marketplace workers. Worker endpoints act only for the
    session's own worker, so a worker who reads an inbox or acts on a
    request is a real account. (A worker that only has to exist -- in the
    recommendation pool -- needs none.)

        worker = worker_accounts.sign_up(client, years_experience=9)   # client now acts as it
        worker_accounts.act_as(client, other_worker)
    """

    role, profile_path = "worker", "workers"

    def sign_up(self, client, name: str = "Ravi", **profile) -> dict:
        """A new worker account (electrical, koramangala, by default), signed
        in on `client`; returns the full worker profile (as GET
        /workers/<id> shows it to its owner)."""
        defaults = {
            "zone_id": "koramangala", "service_radius_km": 8, "category_id": "electrical", "years_experience": 5,
            "price": 400,
        }
        return self._sign_up(client, {"name": name, **defaults, **profile})


@pytest.fixture
def customer_accounts(monkeypatch) -> CustomerAccounts:
    return CustomerAccounts(monkeypatch)


@pytest.fixture
def worker_accounts(monkeypatch) -> WorkerAccounts:
    return WorkerAccounts(monkeypatch)
