"""Session state management for the web frontend."""

from dataclasses import dataclass, field
from typing import Any

from fastapi import Request
from starsessions import load_session

from ..models.paper import Paper, ScoredPaper
from ..models.cluster import TopicCluster


@dataclass
class SessionState:
    """Session-scoped research state."""

    current_step: int = 1
    completed_steps: list[int] = field(default_factory=list)
    query: str = ""
    year_min: int = 2020
    year_max: int = 2024
    limit: int = 50
    papers: list[Paper] = field(default_factory=list)
    scored_papers: list[ScoredPaper] = field(default_factory=list)
    clusters: list[TopicCluster] = field(default_factory=list)
    clarifying_questions: list[dict[str, Any]] = field(default_factory=list)
    selected_answers: dict[str, str] = field(default_factory=dict)
    synthesis: str = ""
    gaps: str = ""
    weight_rel: float = 0.6
    weight_recency: float = 0.2
    weight_cite: float = 0.2
    top_k: int = 30
    source_status: dict[str, str] = field(default_factory=dict)
    run_history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert state to dictionary for session storage."""
        return {
            "current_step": self.current_step,
            "completed_steps": self.completed_steps,
            "query": self.query,
            "year_min": self.year_min,
            "year_max": self.year_max,
            "limit": self.limit,
            "papers": [p.model_dump(mode="json") for p in self.papers],
            "scored_papers": [sp.model_dump(mode="json") for sp in self.scored_papers],
            "clusters": [c.model_dump(mode="json") for c in self.clusters],
            "clarifying_questions": self.clarifying_questions,
            "selected_answers": self.selected_answers,
            "synthesis": self.synthesis,
            "gaps": self.gaps,
            "weight_rel": self.weight_rel,
            "weight_recency": self.weight_recency,
            "weight_cite": self.weight_cite,
            "top_k": self.top_k,
            "source_status": self.source_status,
            "run_history": self.run_history,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SessionState":
        """Create state from dictionary."""
        state = cls()
        state.current_step = data.get("current_step", 1)
        state.completed_steps = data.get("completed_steps", [])
        state.query = data.get("query", "")
        state.year_min = data.get("year_min", 2020)
        state.year_max = data.get("year_max", 2024)
        state.limit = data.get("limit", 50)
        state.papers = [Paper(**p) for p in data.get("papers", [])]
        state.scored_papers = [ScoredPaper(**sp) for sp in data.get("scored_papers", [])]
        state.clusters = [TopicCluster(**c) for c in data.get("clusters", [])]
        state.clarifying_questions = data.get("clarifying_questions", [])
        state.selected_answers = data.get("selected_answers", {})
        state.synthesis = data.get("synthesis", "")
        state.gaps = data.get("gaps", "")
        state.weight_rel = data.get("weight_rel", 0.6)
        state.weight_recency = data.get("weight_recency", 0.2)
        state.weight_cite = data.get("weight_cite", 0.2)
        state.top_k = data.get("top_k", 30)
        state.source_status = data.get("source_status", {})
        state.run_history = data.get("run_history", [])
        return state

    def reset(self) -> None:
        """Reset state to initial values."""
        self.current_step = 1
        self.completed_steps = []
        self.query = ""
        self.papers = []
        self.scored_papers = []
        self.clusters = []
        self.clarifying_questions = []
        self.selected_answers = {}
        self.synthesis = ""
        self.gaps = ""
        self.source_status = {}


async def get_session_state(request: Request) -> SessionState:
    """Get or create session state from request."""
    await load_session(request)
    session = request.session
    if "state" not in session:
        session["state"] = SessionState().to_dict()
    return SessionState.from_dict(session["state"])


async def save_session_state(request: Request, state: SessionState) -> None:
    """Save session state to request session."""
    # Ensure session is loaded
    await load_session(request)
    # Update session data
    request.session["state"] = state.to_dict()
