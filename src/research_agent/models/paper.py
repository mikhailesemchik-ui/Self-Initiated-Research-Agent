"""Pydantic models for papers and scored papers."""

from datetime import datetime
from typing import Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Paper(BaseModel):
    """
    Paper model matching database schema.

    Represents a research paper from arXiv, OpenAlex, or Semantic Scholar.
    """

    model_config = ConfigDict(
        from_attributes=True,
        use_enum_values=True,
        populate_by_name=True,
    )

    paper_id: str = Field(..., description="arXiv ID, OpenAlex ID, or S2 paperId")
    title: str = Field(..., min_length=1, max_length=500, description="Paper title")
    abstract: str = Field(..., min_length=1, description="Paper abstract")
    year: Optional[int] = Field(
        None, ge=1900, le=2100, description="Publication year"
    )
    url: Optional[str] = Field(None, description="Paper URL")
    citations: Optional[int] = Field(None, ge=0, description="Citation count")
    source: Literal["arxiv", "openalex", "s2"] = Field(..., description="Data source")
    created_at: datetime = Field(
        default_factory=datetime.now,
        description="Record creation timestamp",
    )
    updated_at: datetime = Field(
        default_factory=datetime.now,
        description="Record update timestamp",
    )

    @field_validator("title", "abstract")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        """Strip leading/trailing whitespace from text fields."""
        return v.strip()


class ScoredPaper(Paper):
    """
    Paper with ranking scores.

    Extends Paper model with relevance, recency, and citation scores
    computed by the ranking algorithm.
    """

    scored_paper_id: str = Field(
        default_factory=lambda: str(uuid4()),
        description="Unique ID for scored paper",
    )
    query: str = Field(..., description="Query used for scoring")
    rel_score: float = Field(
        ..., ge=0.0, le=1.0, description="Relevance score (cosine similarity)"
    )
    recency_score: float = Field(
        ..., ge=0.0, le=1.0, description="Recency score (normalized year)"
    )
    cite_score: float = Field(
        ..., ge=0.0, le=1.0, description="Citation score (log normalized)"
    )
    total_score: float = Field(
        ..., ge=0.0, le=1.0, description="Weighted total score"
    )
    weight_rel: float = Field(
        default=0.6, ge=0.0, le=1.0, description="Relevance weight (original)"
    )
    weight_recency: float = Field(
        default=0.2, ge=0.0, le=1.0, description="Recency weight (original)"
    )
    weight_cite: float = Field(
        default=0.2, ge=0.0, le=1.0, description="Citation weight (original)"
    )
    # Effective weights after redistribution (when citation data unavailable)
    effective_weight_rel: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Effective relevance weight used"
    )
    effective_weight_recency: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Effective recency weight used"
    )
    effective_weight_cite: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Effective citation weight used"
    )
    weights_redistributed: bool = Field(
        default=False, description="Whether weights were redistributed due to missing data"
    )

    @field_validator("weight_rel", "weight_recency", "weight_cite")
    @classmethod
    def validate_weight(cls, v: float) -> float:
        """Ensure weight is between 0 and 1."""
        if v < 0 or v > 1:
            raise ValueError(f"Weight must be between 0 and 1, got {v}")
        return v

    def model_post_init(self, __context) -> None:
        """Validate that weights sum to approximately 1.0."""
        total_weight = self.weight_rel + self.weight_recency + self.weight_cite
        if abs(total_weight - 1.0) > 1e-6:
            raise ValueError(
                f"Weights must sum to 1.0, got {total_weight:.6f} "
                f"(rel={self.weight_rel}, recency={self.weight_recency}, "
                f"cite={self.weight_cite})"
            )
