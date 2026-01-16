"""Fixtures for UI module tests."""

import pytest

from research_agent.features.ui.base import reset_wizard_state


@pytest.fixture(autouse=True)
def reset_state():
    """Reset wizard state before each test."""
    reset_wizard_state()
    yield
    reset_wizard_state()
