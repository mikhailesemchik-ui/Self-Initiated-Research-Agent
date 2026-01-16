"""Tests for configuration settings."""

import pytest

from research_agent.config import Settings


class TestSecuritySettings:
    """Tests for security-related settings."""

    def test_cors_origins_default(self):
        """Test default CORS origins."""
        settings = Settings()
        assert "http://localhost:3000" in settings.cors_origins
        assert "http://localhost:8000" in settings.cors_origins

    def test_cors_origins_from_comma_separated_string(self):
        """Test parsing CORS origins from comma-separated string."""
        settings = Settings(cors_origins="https://example.com,https://api.example.com")
        assert settings.cors_origins == ["https://example.com", "https://api.example.com"]

    def test_cors_origins_from_list(self):
        """Test CORS origins from list."""
        settings = Settings(cors_origins=["https://example.com"])
        assert settings.cors_origins == ["https://example.com"]

    def test_cors_origins_strips_whitespace(self):
        """Test that CORS origins are trimmed."""
        settings = Settings(cors_origins="  https://example.com  ,  https://api.example.com  ")
        assert settings.cors_origins == ["https://example.com", "https://api.example.com"]

    def test_cookie_secure_default_false(self):
        """Test cookie_secure defaults to False for development."""
        settings = Settings()
        assert settings.cookie_secure is False

    def test_cookie_secure_can_be_true(self):
        """Test cookie_secure can be set to True for production."""
        settings = Settings(cookie_secure=True)
        assert settings.cookie_secure is True

    def test_debug_default_true(self):
        """Test debug defaults to True for development."""
        settings = Settings()
        assert settings.debug is True


class TestEmbeddingsSettings:
    """Tests for embeddings store settings."""

    def test_max_embeddings_default(self):
        """Test default max_embeddings value."""
        settings = Settings()
        assert settings.max_embeddings == 1000

    def test_max_embeddings_can_be_changed(self):
        """Test max_embeddings can be customized."""
        settings = Settings(max_embeddings=5000)
        assert settings.max_embeddings == 5000

    def test_max_embeddings_min_bound(self):
        """Test max_embeddings has minimum of 100."""
        with pytest.raises(ValueError):
            Settings(max_embeddings=50)

    def test_max_embeddings_max_bound(self):
        """Test max_embeddings has maximum of 100000."""
        with pytest.raises(ValueError):
            Settings(max_embeddings=200000)


class TestApplicationSettings:
    """Tests for application settings."""

    def test_log_level_default(self):
        """Test default log level."""
        settings = Settings()
        assert settings.log_level == "INFO"

    def test_log_level_validation(self):
        """Test log level validation."""
        with pytest.raises(ValueError):
            Settings(log_level="INVALID")

    def test_log_level_case_insensitive(self):
        """Test log level is case insensitive."""
        settings = Settings(log_level="debug")
        assert settings.log_level == "DEBUG"

    def test_port_validation(self):
        """Test port validation bounds."""
        with pytest.raises(ValueError):
            Settings(port=0)

        with pytest.raises(ValueError):
            Settings(port=70000)
