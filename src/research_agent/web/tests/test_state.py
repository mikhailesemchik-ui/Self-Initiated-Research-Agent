"""Tests for session state management."""

import pytest

from research_agent.web.state import SessionState
from research_agent.models.paper import Paper


class TestSessionState:
    """Tests for SessionState class."""

    def test_default_state_values(self):
        """Test that default state values are correct."""
        state = SessionState()
        assert state.current_step == 1
        assert state.completed_steps == []
        assert state.query == ""
        assert state.year_min == 2020
        assert state.year_max == 2024
        assert state.limit == 50
        assert state.papers == []
        assert state.scored_papers == []
        assert state.clusters == []
        assert state.weight_rel == 0.6
        assert state.weight_recency == 0.2
        assert state.weight_cite == 0.2
        assert state.top_k == 30

    def test_to_dict_and_from_dict(self):
        """Test state serialization and deserialization."""
        state = SessionState()
        state.query = "machine learning"
        state.current_step = 2
        state.completed_steps = [1]

        # Convert to dict and back
        state_dict = state.to_dict()
        restored_state = SessionState.from_dict(state_dict)

        assert restored_state.query == "machine learning"
        assert restored_state.current_step == 2
        assert restored_state.completed_steps == [1]

    def test_reset(self):
        """Test state reset functionality."""
        state = SessionState()
        state.query = "test query"
        state.current_step = 3
        state.completed_steps = [1, 2]
        state.synthesis = "Some synthesis text"

        state.reset()

        assert state.current_step == 1
        assert state.completed_steps == []
        assert state.query == ""
        assert state.synthesis == ""
        assert state.papers == []

    def test_state_with_papers(self):
        """Test state with paper data."""
        state = SessionState()
        paper = Paper(
            paper_id="arxiv:1234.5678",
            title="Test Paper",
            abstract="Test abstract",
            year=2023,
            url="https://arxiv.org/abs/1234.5678",
            citations=10,
            source="arxiv",
        )
        state.papers = [paper]

        state_dict = state.to_dict()
        restored_state = SessionState.from_dict(state_dict)

        assert len(restored_state.papers) == 1
        assert restored_state.papers[0].title == "Test Paper"
        assert restored_state.papers[0].year == 2023
