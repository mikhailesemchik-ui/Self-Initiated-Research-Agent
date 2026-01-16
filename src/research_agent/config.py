"""Application configuration using Pydantic settings."""

from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.

    All settings can be overridden via environment variables or .env file.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Embeddings
    embeddings_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="SentenceTransformer model name for embeddings",
    )

    # External APIs
    arxiv_base: str = Field(
        default="https://export.arxiv.org/api/query",
        description="arXiv API base URL",
    )
    s2_base: str = Field(
        default="https://api.semanticscholar.org/graph/v1/paper/search",
        description="Semantic Scholar API base URL",
    )
    s2_api_key: Optional[str] = Field(
        default=None,
        description="Semantic Scholar API key (optional)",
    )
    openalex_base: str = Field(
        default="https://api.openalex.org/works",
        description="OpenAlex API base URL (no API key required)",
    )

    # Database
    database_path: Path = Field(
        default=Path("data/research_agent.db"),
        description="SQLite database file path",
    )

    # Vector Store
    chroma_path: Path = Field(
        default=Path("data/chroma"),
        description="Chroma vector store directory path",
    )

    # Application
    log_level: str = Field(
        default="INFO",
        description="Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)",
    )
    host: str = Field(
        default="0.0.0.0",
        description="Host to bind the application to",
    )
    port: int = Field(
        default=7860,
        description="Port to bind the application to",
        ge=1,
        le=65535,
    )

    # Security
    cors_origins: List[str] = Field(
        default=["http://localhost:3000", "http://localhost:8000"],
        description="Allowed CORS origins",
    )
    cookie_secure: bool = Field(
        default=False,
        description="Set to True in production for HTTPS-only cookies",
    )
    debug: bool = Field(
        default=True,
        description="Debug mode - set to False in production",
    )

    # Embeddings Store
    max_embeddings: int = Field(
        default=1000,
        ge=100,
        le=100000,
        description="Maximum embeddings to store before pruning",
    )

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, v):
        """Parse comma-separated CORS origins string."""
        if isinstance(v, str):
            return [origin.strip() for origin in v.split(",") if origin.strip()]
        return v

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        """Validate log level is one of the standard Python logging levels."""
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        v_upper = v.upper()
        if v_upper not in valid_levels:
            raise ValueError(f"log_level must be one of {valid_levels}, got {v}")
        return v_upper

    @field_validator("database_path", "chroma_path")
    @classmethod
    def validate_paths(cls, v: Path) -> Path:
        """Ensure parent directory exists for database and chroma paths."""
        # Create parent directory if it doesn't exist
        v.parent.mkdir(parents=True, exist_ok=True)
        return v


@lru_cache
def get_settings() -> Settings:
    """
    Get cached settings instance.

    Returns:
        Settings: Application settings singleton

    Example:
        >>> settings = get_settings()
        >>> print(settings.database_path)
        data/research_agent.db
    """
    return Settings()
