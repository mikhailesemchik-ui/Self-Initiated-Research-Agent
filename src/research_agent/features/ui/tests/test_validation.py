"""Tests for UI validation functions."""

from research_agent.features.ui.validation import validate_search_inputs


class TestValidateSearchInputs:
    """Tests for validate_search_inputs function."""

    def test_valid_inputs(self):
        """Test that valid inputs enable the search button."""
        button_update, message = validate_search_inputs("machine learning", 2020, 2024)
        assert button_update.get("interactive") is True
        assert "Ready to search" in message

    def test_empty_query_disables_button(self):
        """Test that empty query disables the search button."""
        button_update, message = validate_search_inputs("", 2020, 2024)
        assert button_update.get("interactive") is False
        assert "enter a search query" in message

    def test_whitespace_only_query_disables_button(self):
        """Test that whitespace-only query disables the search button."""
        button_update, message = validate_search_inputs("   ", 2020, 2024)
        assert button_update.get("interactive") is False
        assert "enter a search query" in message

    def test_invalid_year_range_disables_button(self):
        """Test that min > max year disables the search button."""
        button_update, message = validate_search_inputs("test", 2024, 2020)
        assert button_update.get("interactive") is False
        assert "Invalid year range" in message

    def test_equal_years_valid(self):
        """Test that equal min and max years is valid."""
        button_update, message = validate_search_inputs("test", 2022, 2022)
        assert button_update.get("interactive") is True
        assert "Ready to search" in message
