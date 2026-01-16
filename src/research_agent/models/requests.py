"""Pydantic models for API requests and responses."""

from typing import List, Optional

from pydantic import BaseModel, Field, field_validator

from .cluster import TopicCluster
from .paper import Paper, ScoredPaper


class SearchRequest(BaseModel):
    """Request model for /api/search endpoint."""

    query: str = Field(..., min_length=1, max_length=500, description="Research topic")
    years: Optional[List[int]] = Field(
        None, min_length=2, max_length=2, description="[from_year, to_year] range"
    )
    limit: int = Field(default=50, ge=1, le=200, description="Max papers to fetch")

    @field_validator("years")
    @classmethod
    def validate_year_range(cls, v: Optional[List[int]]) -> Optional[List[int]]:
        """Validate year range if provided."""
        if v is not None:
            if len(v) != 2:
                raise ValueError("years must be [from_year, to_year]")
            if v[0] > v[1]:
                raise ValueError("from_year must be <= to_year")
            if v[0] < 1900 or v[1] > 2100:
                raise ValueError("years must be between 1900 and 2100")
        return v


class RankingWeights(BaseModel):
    """Ranking weights for scoring papers."""

    rel: float = Field(default=0.6, ge=0.0, le=1.0, description="Relevance weight")
    recency: float = Field(default=0.2, ge=0.0, le=1.0, description="Recency weight")
    cite: float = Field(default=0.2, ge=0.0, le=1.0, description="Citation weight")

    def model_post_init(self, __context) -> None:
        """Validate that weights sum to 1.0."""
        total = self.rel + self.recency + self.cite
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Weights must sum to 1.0, got {total:.6f} "
                f"(rel={self.rel}, recency={self.recency}, cite={self.cite})"
            )


class RankRequest(BaseModel):
    """Request model for /api/rank endpoint."""

    query: str = Field(..., min_length=1, description="Query for relevance scoring")
    paper_ids: List[str] = Field(..., min_length=1, description="Paper IDs to rank")
    weights: RankingWeights = Field(
        default_factory=RankingWeights,
        description="Ranking weights",
    )
    k: int = Field(default=30, ge=1, le=100, description="Number of top papers to return")


class ClusterRequest(BaseModel):
    """Request model for /api/cluster endpoint."""

    paper_ids: List[str] = Field(..., min_length=3, description="Paper IDs to cluster (min 3)")
    query: str = Field(..., min_length=1, description="Query for cluster labeling")
    n: Optional[int] = Field(
        None, ge=2, le=20, description="Number of clusters (auto-detect if None)"
    )


class ReportRequest(BaseModel):
    """Request model for /api/report endpoint."""

    query: str = Field(..., min_length=1, description="Research query")
    paper_ids: List[str] = Field(..., min_length=1, description="Papers to include in report")
    weights: RankingWeights = Field(
        default_factory=RankingWeights,
        description="Ranking weights used",
    )


class SearchResponse(BaseModel):
    """Response model for /api/search endpoint."""

    papers: List[Paper] = Field(default_factory=list, description="Found papers")
    count: int = Field(default=0, ge=0, description="Total papers found")
    query: str = Field(..., description="Search query used")
    sources: List[str] = Field(default_factory=list, description="Sources searched")


class RankResponse(BaseModel):
    """Response model for /api/rank endpoint."""

    scored_papers: List[ScoredPaper] = Field(
        default_factory=list, description="Scored and ranked papers"
    )
    count: int = Field(default=0, ge=0, description="Total papers ranked")
    weights_used: Optional[dict] = Field(default=None, description="Ranking weights used")


class ClusterResponse(BaseModel):
    """Response model for /api/cluster endpoint."""

    clusters: List[TopicCluster] = Field(default_factory=list, description="Topic clusters")
    count: int = Field(default=0, ge=0, description="Number of clusters")
    method: str = Field(default="kmeans", description="Clustering method used")
