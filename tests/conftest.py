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


class CustomerAccounts:
    """Signed-in marketplace customers for API tests. Customer-owned
    endpoints act only for the session's own customer, so a test customer is
    a real account: signed up through /auth/signup, with a unique login phone
    and cheap password hashing (production keeps scrypt).

        customer = customer_accounts.sign_up(client)        # client now acts as it
        customer_accounts.act_as(client, other_customer)    # switch the client's session
        customer_accounts.sign_out(client)                  # anonymous again
    """

    def __init__(self, monkeypatch):
        from marketplace import auth, routes  # only for the tests that ask for this fixture
        monkeypatch.setattr(auth, "PASSWORD_HASH_METHOD", "pbkdf2:sha256:1")
        self._cookie = routes.SESSION_COOKIE
        self._tokens: dict[str, str] = {}

    def sign_up(self, client, name: str = "Asha", zone_id: str = "koramangala") -> dict:
        """A new customer account, signed in on `client`; returns the full
        customer profile (as GET /customers/<id> shows it to its owner)."""
        import uuid
        self.sign_out(client)  # a signup would otherwise end the client's current session
        phone = f"9{uuid.uuid4().int % 10**9:09d}"
        response = client.post("/api/marketplace/auth/signup", json={
            "role": "customer", "phone": phone, "password": "correct horse battery", "name": name, "zone_id": zone_id,
        })
        assert response.status_code == 201, response.get_json()
        customer_id = response.get_json()["profile"]["id"]
        self._tokens[customer_id] = client.get_cookie(self._cookie).value
        profile = client.get(f"/api/marketplace/customers/{customer_id}")
        assert profile.status_code == 200, profile.get_json()
        return profile.get_json()

    def act_as(self, client, customer: dict):
        """`client`, now signed in as `customer` (one signed up here)."""
        client.set_cookie(self._cookie, self._tokens[customer["id"]])
        return client

    def sign_out(self, client):
        """`client` with no session cookie (the session itself stays valid)."""
        client.delete_cookie(self._cookie)
        return client


@pytest.fixture
def customer_accounts(monkeypatch) -> CustomerAccounts:
    return CustomerAccounts(monkeypatch)
