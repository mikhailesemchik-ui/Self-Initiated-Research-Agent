"""Pydantic models for topic clusters."""

from datetime import datetime
from typing import List
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class TopicCluster(BaseModel):
    """
    Topic cluster model.

    Represents a group of papers clustered by topic using k-means
    on paper embeddings.
    """

    model_config = ConfigDict(
        from_attributes=True,
        use_enum_values=True,
        populate_by_name=True,
    )

    cluster_id: str = Field(
        default_factory=lambda: str(uuid4()),
        description="Unique cluster ID",
    )
    label: str = Field(
        ..., min_length=1, max_length=200, description="Auto-generated cluster label"
    )
    paper_ids: List[str] = Field(
        ..., min_length=1, description="IDs of papers in this cluster"
    )
    query: str = Field(..., description="Query used for clustering")
    created_at: datetime = Field(
        default_factory=datetime.now,
        description="Cluster creation timestamp",
    )

    @property
    def size(self) -> int:
        """Get number of papers in cluster."""
        return len(self.paper_ids)
