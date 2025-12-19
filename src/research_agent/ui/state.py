"""Gradio state management for research agent UI."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..models.cluster import TopicCluster
from ..models.paper import Paper, ScoredPaper
from ..models.report import ResearchReport


@dataclass
class AppState:
    """
    Application state for Gradio UI.

    Stores data shared across tabs.
    """

    # Search results
    papers: List[Paper] = field(default_factory=list)
    query: str = ""

    # Ranking results
    scored_papers: List[ScoredPaper] = field(default_factory=list)
    weights: Dict[str, float] = field(
        default_factory=lambda: {"rel": 0.6, "recency": 0.2, "cite": 0.2}
    )

    # Clustering results
    clusters: List[TopicCluster] = field(default_factory=list)

    # Report
    report: Optional[ResearchReport] = None

    # Clarification
    clarifying_questions: List[Dict] = field(default_factory=list)
    answers: Dict[str, str] = field(default_factory=dict)

    def reset(self):
        """Reset all state."""
        self.papers = []
        self.query = ""
        self.scored_papers = []
        self.weights = {"rel": 0.6, "recency": 0.2, "cite": 0.2}
        self.clusters = []
        self.report = None
        self.clarifying_questions = []
        self.answers = {}


# Global state instance
_state = AppState()


def get_state() -> AppState:
    """
    Get global state instance.

    Returns:
        AppState: Global state
    """
    return _state


def reset_state():
    """Reset global state."""
    _state.reset()
