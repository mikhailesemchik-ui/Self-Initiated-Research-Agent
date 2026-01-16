"""Tests for wizard flow functionality."""

from unittest.mock import Mock

import pytest

from research_agent.features.ui.base import (
    get_step_status,
    update_progress_indicator,
    validate_step,
    wizard_state,
)
from research_agent.features.ui.presets import (
    apply_ranking_preset,
    compare_runs,
    display_run_history,
    get_run_choices,
    load_search_preset,
    save_run_to_history,
    save_search_preset,
)
from research_agent.features.ui.settings import (
    load_current_settings,
    save_settings,
)


@pytest.fixture
def reset_wizard_state():
    """Reset wizard state before each test."""
    wizard_state.update(
        {
            "current_step": 1,
            "completed_steps": [],
            "can_proceed": False,
            "papers": [],
            "scored_papers": [],
            "clusters": [],
            "synthesis": "",
            "gaps": "",
            "clarifying_questions": [],
            "query": "",
            "saved_searches": {},
            "run_history": [],
            "settings": {
                "embeddings_model": "BAAI/bge-small-en-v1.5",
                "default_top_k": 30,
                "cluster_min": 2,
                "cluster_max": 10,
                "default_year_min": 2020,
                "default_year_max": 2024,
            },
        }
    )
    yield
    # Cleanup after test
    wizard_state.update(
        {
            "current_step": 1,
            "completed_steps": [],
            "can_proceed": False,
            "papers": [],
            "scored_papers": [],
            "clusters": [],
            "synthesis": "",
            "gaps": "",
            "clarifying_questions": [],
            "query": "",
            "saved_searches": {},
            "run_history": [],
            "settings": {
                "embeddings_model": "BAAI/bge-small-en-v1.5",
                "default_top_k": 30,
                "cluster_min": 2,
                "cluster_max": 10,
                "default_year_min": 2020,
                "default_year_max": 2024,
            },
        }
    )


class TestWizardStateManagement:
    """Tests for wizard state management functions."""

    def test_get_step_status_pending(self, reset_wizard_state):
        """Test step status for pending steps."""
        wizard_state["current_step"] = 1
        wizard_state["completed_steps"] = []

        assert get_step_status(1) == "▶️"  # Current step
        assert get_step_status(2) == "⏸️"  # Pending step

    def test_get_step_status_completed(self, reset_wizard_state):
        """Test step status for completed steps."""
        wizard_state["current_step"] = 2
        wizard_state["completed_steps"] = [1]

        assert get_step_status(1) == "✅"  # Completed
        assert get_step_status(2) == "▶️"  # Current

    def test_update_progress_indicator(self, reset_wizard_state):
        """Test progress indicator generation."""
        wizard_state["current_step"] = 2
        wizard_state["completed_steps"] = [1]

        indicator = update_progress_indicator()

        assert "Progress" in indicator
        assert "Step 1: Search" in indicator
        assert "Step 2: Rank & Cluster" in indicator
        assert "✅" in indicator  # Completed step 1
        assert "▶️" in indicator  # Current step 2

    def test_validate_step_1_no_papers(self, reset_wizard_state):
        """Test step 1 validation fails with no papers."""
        wizard_state["papers"] = []
        assert validate_step(1) is False

    def test_validate_step_1_with_papers(self, reset_wizard_state):
        """Test step 1 validation succeeds with papers."""
        wizard_state["papers"] = [Mock()]
        assert validate_step(1) is True

    def test_validate_step_2_incomplete(self, reset_wizard_state):
        """Test step 2 validation fails without scored papers and clusters."""
        wizard_state["scored_papers"] = []
        wizard_state["clusters"] = []
        assert validate_step(2) is False

    def test_validate_step_2_complete(self, reset_wizard_state):
        """Test step 2 validation succeeds with scored papers and clusters."""
        wizard_state["scored_papers"] = [Mock()]
        wizard_state["clusters"] = [Mock()]
        assert validate_step(2) is True

    def test_validate_step_3_always_valid(self, reset_wizard_state):
        """Test step 3 (review) is always valid (optional)."""
        assert validate_step(3) is True

    def test_validate_step_4_always_valid(self, reset_wizard_state):
        """Test step 4 (report) is always valid (no next step)."""
        assert validate_step(4) is True


class TestRankingPresets:
    """Tests for ranking preset functionality."""

    def test_apply_balanced_preset(self, reset_wizard_state):
        """Test applying balanced ranking preset."""
        rel, rec, cite, msg = apply_ranking_preset("Balanced")

        assert rel == 0.6
        assert rec == 0.2
        assert cite == 0.2
        assert "Balanced" in msg
        assert "Equal consideration" in msg

    def test_apply_freshness_preset(self, reset_wizard_state):
        """Test applying freshness ranking preset."""
        rel, rec, cite, msg = apply_ranking_preset("Freshness")

        assert rel == 0.4
        assert rec == 0.5
        assert cite == 0.1
        assert "Freshness" in msg

    def test_apply_academic_preset(self, reset_wizard_state):
        """Test applying academic ranking preset."""
        rel, rec, cite, msg = apply_ranking_preset("Academic")

        assert rel == 0.3
        assert rec == 0.2
        assert cite == 0.5
        assert "Academic" in msg

    def test_apply_exploratory_preset(self, reset_wizard_state):
        """Test applying exploratory ranking preset."""
        rel, rec, cite, msg = apply_ranking_preset("Exploratory")

        assert rel == 0.5
        assert rec == 0.3
        assert cite == 0.2
        assert "Exploratory" in msg

    def test_apply_invalid_preset(self, reset_wizard_state):
        """Test applying invalid preset returns defaults."""
        rel, rec, cite, msg = apply_ranking_preset("InvalidPreset")

        assert rel == 0.6
        assert rec == 0.2
        assert cite == 0.2
        assert msg == ""


class TestSavedSearchPresets:
    """Tests for saved search preset functionality."""

    def test_save_search_preset_valid(self, reset_wizard_state):
        """Test saving a valid search preset."""
        dropdown_update, status_msg = save_search_preset(
            "ML 2024", "machine learning", 2024, 2024, 50, 0.6, 0.2, 0.2
        )

        assert "ML 2024" in wizard_state["saved_searches"]
        assert wizard_state["saved_searches"]["ML 2024"]["query"] == "machine learning"
        assert wizard_state["saved_searches"]["ML 2024"]["year_min"] == 2024
        assert wizard_state["saved_searches"]["ML 2024"]["year_max"] == 2024
        assert wizard_state["saved_searches"]["ML 2024"]["limit"] == 50
        assert wizard_state["saved_searches"]["ML 2024"]["weight_rel"] == 0.6
        assert wizard_state["saved_searches"]["ML 2024"]["weight_recency"] == 0.2
        assert wizard_state["saved_searches"]["ML 2024"]["weight_cite"] == 0.2
        assert "Saved **ML 2024**" in status_msg

    def test_save_search_preset_empty_name(self, reset_wizard_state):
        """Test saving preset with empty name fails."""
        dropdown_update, status_msg = save_search_preset(
            "", "machine learning", 2024, 2024, 50, 0.6, 0.2, 0.2
        )

        assert "Please enter a name" in status_msg
        assert len(wizard_state["saved_searches"]) == 0

    def test_save_search_preset_whitespace_name(self, reset_wizard_state):
        """Test saving preset with whitespace-only name fails."""
        dropdown_update, status_msg = save_search_preset(
            "   ", "machine learning", 2024, 2024, 50, 0.6, 0.2, 0.2
        )

        assert "Please enter a name" in status_msg
        assert len(wizard_state["saved_searches"]) == 0

    def test_load_search_preset_valid(self, reset_wizard_state):
        """Test loading a valid search preset."""
        # First save a preset with weights
        wizard_state["saved_searches"]["ML 2024"] = {
            "query": "machine learning",
            "year_min": 2024,
            "year_max": 2024,
            "limit": 50,
            "weight_rel": 0.6,
            "weight_recency": 0.2,
            "weight_cite": 0.2,
        }

        query, year_min, year_max, limit, w_rel, w_rec, w_cite, status = load_search_preset(
            "ML 2024"
        )

        assert query == "machine learning"
        assert year_min == 2024
        assert year_max == 2024
        assert limit == 50
        assert w_rel == 0.6
        assert w_rec == 0.2
        assert w_cite == 0.2
        assert "Loaded **ML 2024**" in status

    def test_load_search_preset_invalid(self, reset_wizard_state):
        """Test loading invalid preset returns defaults."""
        query, year_min, year_max, limit, w_rel, w_rec, w_cite, status = load_search_preset(
            "NonExistent"
        )

        assert query == ""
        assert year_min == 2020
        assert year_max == 2024
        assert limit == 50
        assert w_rel == 0.6
        assert w_rec == 0.2
        assert w_cite == 0.2
        assert status == ""

    def test_load_search_preset_legacy_without_weights(self, reset_wizard_state):
        """Test loading legacy preset without weights uses defaults."""
        # Old preset format without weight keys
        wizard_state["saved_searches"]["Legacy"] = {
            "query": "old query",
            "year_min": 2020,
            "year_max": 2023,
            "limit": 30,
        }

        query, year_min, year_max, limit, w_rel, w_rec, w_cite, status = load_search_preset(
            "Legacy"
        )

        assert query == "old query"
        assert year_min == 2020
        assert year_max == 2023
        assert limit == 30
        assert w_rel == 0.6  # Default
        assert w_rec == 0.2  # Default
        assert w_cite == 0.2  # Default

    def test_save_multiple_presets(self, reset_wizard_state):
        """Test saving multiple search presets."""
        save_search_preset("Preset1", "query1", 2020, 2024, 30, 0.6, 0.2, 0.2)
        save_search_preset("Preset2", "query2", 2023, 2024, 50, 0.4, 0.3, 0.3)

        assert len(wizard_state["saved_searches"]) == 2
        assert "Preset1" in wizard_state["saved_searches"]
        assert "Preset2" in wizard_state["saved_searches"]


class TestRunHistory:
    """Tests for run history tracking functionality."""

    def test_save_run_to_history_basic(self, reset_wizard_state):
        """Test saving a basic run to history."""
        wizard_state["query"] = "machine learning"
        wizard_state["papers"] = [Mock()] * 10
        wizard_state["scored_papers"] = [Mock()] * 8
        wizard_state["clusters"] = [Mock()] * 3
        wizard_state["synthesis"] = "This is a synthesis"

        save_run_to_history()

        assert len(wizard_state["run_history"]) == 1
        run = wizard_state["run_history"][0]
        assert run["query"] == "machine learning"
        assert run["papers_found"] == 10
        assert run["papers_ranked"] == 8
        assert run["clusters_found"] == 3
        assert "timestamp" in run

    def test_save_run_to_history_max_limit(self, reset_wizard_state):
        """Test run history keeps only last 10 runs."""
        wizard_state["query"] = "test"
        wizard_state["papers"] = [Mock()]
        wizard_state["scored_papers"] = [Mock()]
        wizard_state["clusters"] = [Mock()]
        wizard_state["synthesis"] = "test"

        # Add 12 runs
        for i in range(12):
            wizard_state["query"] = f"query_{i}"
            save_run_to_history()

        assert len(wizard_state["run_history"]) == 10
        # Most recent should be first
        assert wizard_state["run_history"][0]["query"] == "query_11"

    def test_display_run_history_empty(self, reset_wizard_state):
        """Test displaying empty run history."""
        display = display_run_history()

        assert "No Run History" in display
        assert "Complete a research run" in display

    def test_display_run_history_with_runs(self, reset_wizard_state):
        """Test displaying run history with runs."""
        wizard_state["run_history"] = [
            {
                "timestamp": "2024-12-22 10:00:00",
                "query": "test query",
                "papers_found": 10,
                "papers_ranked": 8,
                "clusters_found": 3,
                "synthesis_preview": "Preview text",
            }
        ]

        display = display_run_history()

        assert "1 recent research runs" in display
        assert "test query" in display
        assert "2024-12-22 10:00:00" in display
        assert "10" in display  # papers found
        assert "8" in display  # papers ranked
        assert "3" in display  # clusters

    def test_get_run_choices_empty(self, reset_wizard_state):
        """Test getting run choices from empty history."""
        choices = get_run_choices()
        assert choices == []

    def test_get_run_choices_with_runs(self, reset_wizard_state):
        """Test getting run choices with runs in history."""
        wizard_state["run_history"] = [
            {
                "query": "Query 1",
                "timestamp": "2024-12-22 10:00:00",
            },
            {
                "query": "Query 2",
                "timestamp": "2024-12-22 11:00:00",
            },
        ]

        choices = get_run_choices()

        assert len(choices) == 2
        assert "Run 1: Query 1" in choices[0]
        assert "Run 2: Query 2" in choices[1]


class TestReportDiffComparison:
    """Tests for report diff comparison functionality."""

    def test_compare_runs_no_selection(self, reset_wizard_state):
        """Test comparing runs with no selection."""
        diff, report1, report2 = compare_runs("", "")

        assert "Select Two Runs" in diff
        assert report1 == ""
        assert report2 == ""

    def test_compare_runs_valid(self, reset_wizard_state):
        """Test comparing two valid runs."""
        wizard_state["run_history"] = [
            {
                "query": "Query 1",
                "timestamp": "2024-12-22 10:00:00",
                "papers_found": 10,
                "papers_ranked": 8,
                "clusters_found": 3,
                "synthesis_preview": "Synthesis 1 text",
            },
            {
                "query": "Query 2",
                "timestamp": "2024-12-22 11:00:00",
                "papers_found": 12,
                "papers_ranked": 10,
                "clusters_found": 4,
                "synthesis_preview": "Synthesis 2 text",
            },
        ]

        diff, report1, report2 = compare_runs(
            "Run 1: Query 1 (2024-12-22 10:00:00)",
            "Run 2: Query 2 (2024-12-22 11:00:00)",
        )

        assert "Query 1" in report1
        assert "Query 2" in report2
        assert "10:00:00" in report1
        assert "11:00:00" in report2

    def test_compare_runs_invalid_index(self, reset_wizard_state):
        """Test comparing runs with invalid indices."""
        wizard_state["run_history"] = []

        diff, report1, report2 = compare_runs(
            "Run 1: Query 1 (2024-12-22 10:00:00)",
            "Run 2: Query 2 (2024-12-22 11:00:00)",
        )

        assert "Invalid Selection" in diff or "Comparison Error" in diff

    def test_compare_runs_identical(self, reset_wizard_state):
        """Test comparing identical runs."""
        wizard_state["run_history"] = [
            {
                "query": "Same Query",
                "timestamp": "2024-12-22 10:00:00",
                "papers_found": 10,
                "papers_ranked": 8,
                "clusters_found": 3,
                "synthesis_preview": "Same synthesis text",
            },
            {
                "query": "Same Query",
                "timestamp": "2024-12-22 11:00:00",
                "papers_found": 10,
                "papers_ranked": 8,
                "clusters_found": 3,
                "synthesis_preview": "Same synthesis text",
            },
        ]

        diff, report1, report2 = compare_runs(
            "Run 1: Same Query (2024-12-22 10:00:00)",
            "Run 2: Same Query (2024-12-22 11:00:00)",
        )

        assert "No Differences" in diff or "identical" in diff.lower()


class TestSettingsManagement:
    """Tests for settings management functionality."""

    def test_save_settings_valid(self, reset_wizard_state):
        """Test saving valid settings."""
        result = save_settings(
            "BAAI/bge-large-en-v1.5",
            50,
            3,
            12,
            2015,
            2025,
        )

        assert wizard_state["settings"]["embeddings_model"] == "BAAI/bge-large-en-v1.5"
        assert wizard_state["settings"]["default_top_k"] == 50
        assert wizard_state["settings"]["cluster_min"] == 3
        assert wizard_state["settings"]["cluster_max"] == 12
        assert wizard_state["settings"]["default_year_min"] == 2015
        assert wizard_state["settings"]["default_year_max"] == 2025
        assert "Settings Saved" in result

    def test_load_current_settings_defaults(self, reset_wizard_state):
        """Test loading default settings."""
        (
            model,
            top_k,
            cluster_min,
            cluster_max,
            year_min,
            year_max,
        ) = load_current_settings()

        assert model == "BAAI/bge-small-en-v1.5"
        assert top_k == 30
        assert cluster_min == 2
        assert cluster_max == 10
        assert year_min == 2020
        assert year_max == 2024

    def test_load_current_settings_after_save(self, reset_wizard_state):
        """Test loading settings after saving new values."""
        save_settings(
            "BAAI/bge-large-en-v1.5",
            50,
            3,
            12,
            2015,
            2025,
        )

        (
            model,
            top_k,
            cluster_min,
            cluster_max,
            year_min,
            year_max,
        ) = load_current_settings()

        assert model == "BAAI/bge-large-en-v1.5"
        assert top_k == 50
        assert cluster_min == 3
        assert cluster_max == 12
        assert year_min == 2015
        assert year_max == 2025

    def test_settings_persist_across_operations(self, reset_wizard_state):
        """Test settings persist across multiple operations."""
        save_settings("custom-model", 75, 4, 8, 2010, 2023)

        # Perform other operations
        wizard_state["papers"] = [Mock()]
        wizard_state["query"] = "test"

        # Load settings again
        model, top_k, _, _, _, _ = load_current_settings()

        assert model == "custom-model"
        assert top_k == 75


class TestIntegration:
    """Integration tests for complete wizard workflows."""

    def test_complete_wizard_flow_simulation(self, reset_wizard_state):
        """Test simulating a complete wizard flow."""
        # Step 1: Add papers
        wizard_state["papers"] = [Mock() for _ in range(10)]
        wizard_state["query"] = "test query"
        wizard_state["completed_steps"].append(1)
        assert validate_step(1) is True

        # Step 2: Add scored papers and clusters
        wizard_state["scored_papers"] = [Mock() for _ in range(8)]
        wizard_state["clusters"] = [Mock() for _ in range(3)]
        wizard_state["completed_steps"].append(2)
        assert validate_step(2) is True

        # Step 3: Review (always valid)
        wizard_state["completed_steps"].append(3)
        assert validate_step(3) is True

        # Step 4: Generate report and save to history
        wizard_state["synthesis"] = "Test synthesis" * 20  # Long enough
        wizard_state["completed_steps"].append(4)
        save_run_to_history()

        assert len(wizard_state["run_history"]) == 1
        assert wizard_state["run_history"][0]["query"] == "test query"

    def test_preset_workflow(self, reset_wizard_state):
        """Test complete workflow with presets."""
        # Save search preset with weights
        save_search_preset("Test Search", "AI research", 2023, 2024, 40, 0.6, 0.2, 0.2)

        # Apply ranking preset
        rel, rec, cite, _ = apply_ranking_preset("Academic")

        # Save settings
        save_settings("BAAI/bge-base-en-v1.5", 40, 2, 10, 2023, 2024)

        # Verify all saved correctly
        assert "Test Search" in wizard_state["saved_searches"]
        assert wizard_state["saved_searches"]["Test Search"]["weight_rel"] == 0.6
        assert cite == 0.5  # Academic preset emphasizes citations
        assert wizard_state["settings"]["embeddings_model"] == "BAAI/bge-base-en-v1.5"

    def test_history_and_comparison_workflow(self, reset_wizard_state):
        """Test history tracking and comparison workflow."""
        # Create first run
        wizard_state["query"] = "First query"
        wizard_state["papers"] = [Mock()] * 5
        wizard_state["scored_papers"] = [Mock()] * 5
        wizard_state["clusters"] = [Mock()] * 2
        wizard_state["synthesis"] = "First synthesis"
        save_run_to_history()

        # Create second run
        wizard_state["query"] = "Second query"
        wizard_state["papers"] = [Mock()] * 8
        wizard_state["scored_papers"] = [Mock()] * 8
        wizard_state["clusters"] = [Mock()] * 3
        wizard_state["synthesis"] = "Second synthesis"
        save_run_to_history()

        # Verify history
        assert len(wizard_state["run_history"]) == 2

        # Get choices
        choices = get_run_choices()
        assert len(choices) == 2

        # Compare runs
        diff, report1, report2 = compare_runs(choices[0], choices[1])
        assert "First query" in report1 or "Second query" in report1
        assert report2 != ""
