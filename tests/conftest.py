"""
Shared pytest fixtures for the test suite.
"""

from pathlib import Path

import pytest


@pytest.fixture
def project_root() -> Path:
    """Absolute path to the repository root, for tests that check the real committed config files."""
    return Path(__file__).resolve().parent.parent
