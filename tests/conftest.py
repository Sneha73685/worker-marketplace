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
