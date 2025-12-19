"""Pydantic models for research reports."""

from datetime import datetime
from typing import Dict, List
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from .cluster import TopicCluster
from .paper import ScoredPaper


class ResearchReport(BaseModel):
    """
    Complete research report model.

    Contains query, ranked papers, clusters, synthesis, and research gaps.
    """

    model_config = ConfigDict(
        from_attributes=True,
        use_enum_values=True,
        populate_by_name=True,
    )

    report_id: str = Field(
        default_factory=lambda: str(uuid4()),
        description="Unique report ID",
    )
    query: str = Field(..., description="Research query")
    criteria: Dict[str, float] = Field(
        ..., description="Ranking weights used (rel, recency, cite)"
    )
    top_papers: List[ScoredPaper] = Field(
        ..., min_length=1, description="Top-ranked papers"
    )
    clusters: List[TopicCluster] = Field(
        ..., min_length=1, description="Topic clusters"
    )
    synthesis_md: str = Field(
        ..., min_length=1, description="Synthesis markdown with citations"
    )
    gaps_md: str = Field(
        ..., min_length=1, description="Research gaps markdown"
    )
    created_at: datetime = Field(
        default_factory=datetime.now,
        description="Report creation timestamp",
    )

    @property
    def paper_count(self) -> int:
        """Get number of papers in report."""
        return len(self.top_papers)

    @property
    def cluster_count(self) -> int:
        """Get number of clusters in report."""
        return len(self.clusters)
