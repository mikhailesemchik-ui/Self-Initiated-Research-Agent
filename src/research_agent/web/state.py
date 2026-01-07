"""Session state management for the web frontend."""

import logging
from dataclasses import dataclass, field
from typing import Any

from fastapi import Request
from starsessions import load_session

from ..models.cluster import TopicCluster
from ..models.paper import Paper, ScoredPaper

logger = logging.getLogger(__name__)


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
    refined_papers: list[ScoredPaper] = field(default_factory=list)  # Filtered subset for Report
    clusters: list[TopicCluster] = field(default_factory=list)
    clarifying_questions: list[dict[str, Any]] = field(default_factory=list)
    selected_answers: dict[str, str] = field(default_factory=dict)
    synthesis: str = ""
    gaps: str = ""
    # RP-05 FIX: Track papers/clusters used for current report (for correct export)
    report_papers: list[ScoredPaper] = field(default_factory=list)
    report_clusters: list[TopicCluster] = field(default_factory=list)
    weight_rel: float = 0.6
    weight_recency: float = 0.2
    weight_cite: float = 0.2
    top_k: int = 30
    source_status: dict[str, str] = field(default_factory=dict)
    run_history: list[dict[str, Any]] = field(default_factory=list)
    active_report_id: str | None = None  # Tracks which report is currently active

    # Relevance gating config
    enable_relevance_gate: bool = True
    relevance_hard_threshold: float = 0.25
    relevance_soft_threshold: float = 0.45
    rejection_log: list[dict[str, Any]] = field(default_factory=list)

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
            "refined_papers": [rp.model_dump(mode="json") for rp in self.refined_papers],
            "clusters": [c.model_dump(mode="json") for c in self.clusters],
            "clarifying_questions": self.clarifying_questions,
            "selected_answers": self.selected_answers,
            "synthesis": self.synthesis,
            "gaps": self.gaps,
            "report_papers": [rp.model_dump(mode="json") for rp in self.report_papers],
            "report_clusters": [rc.model_dump(mode="json") for rc in self.report_clusters],
            "weight_rel": self.weight_rel,
            "weight_recency": self.weight_recency,
            "weight_cite": self.weight_cite,
            "top_k": self.top_k,
            "source_status": self.source_status,
            "run_history": self.run_history,
            "active_report_id": self.active_report_id,
            # Relevance gating config
            "enable_relevance_gate": self.enable_relevance_gate,
            "relevance_hard_threshold": self.relevance_hard_threshold,
            "relevance_soft_threshold": self.relevance_soft_threshold,
            "rejection_log": self.rejection_log,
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
        state.refined_papers = [ScoredPaper(**rp) for rp in data.get("refined_papers", [])]
        state.clusters = [TopicCluster(**c) for c in data.get("clusters", [])]
        state.clarifying_questions = data.get("clarifying_questions", [])
        state.selected_answers = data.get("selected_answers", {})
        state.synthesis = data.get("synthesis", "")
        state.gaps = data.get("gaps", "")
        # RP-05 FIX: Restore report papers/clusters for correct export
        state.report_papers = [ScoredPaper(**rp) for rp in data.get("report_papers", [])]
        state.report_clusters = [TopicCluster(**rc) for rc in data.get("report_clusters", [])]
        state.weight_rel = data.get("weight_rel", 0.6)
        state.weight_recency = data.get("weight_recency", 0.2)
        state.weight_cite = data.get("weight_cite", 0.2)
        state.top_k = data.get("top_k", 30)
        state.source_status = data.get("source_status", {})
        state.run_history = data.get("run_history", [])
        state.active_report_id = data.get("active_report_id")
        # Relevance gating config
        state.enable_relevance_gate = data.get("enable_relevance_gate", True)
        state.relevance_hard_threshold = data.get("relevance_hard_threshold", 0.25)
        state.relevance_soft_threshold = data.get("relevance_soft_threshold", 0.45)
        state.rejection_log = data.get("rejection_log", [])
        return state

    def reset(self) -> None:
        """Reset state to initial values."""
        self.current_step = 1
        self.completed_steps = []
        self.query = ""
        self.papers = []
        self.scored_papers = []
        self.refined_papers = []
        self.clusters = []
        self.clarifying_questions = []
        self.selected_answers = {}
        self.synthesis = ""
        self.gaps = ""
        self.report_papers = []
        self.report_clusters = []
        self.source_status = {}
        self.active_report_id = None
        self.rejection_log = []


async def get_session_state(request: Request) -> SessionState:
    """Get or create session state from request."""
    await load_session(request)
    session = request.session
    session_id = getattr(request.state, "session_id", "unknown")

    if "state" not in session:
        logger.info(f"Creating new session state (session_id={session_id})")
        session["state"] = SessionState().to_dict()
    else:
        data = session["state"]
        papers_count = len(data.get("papers", []))
        scored_count = len(data.get("scored_papers", []))
        clusters_count = len(data.get("clusters", []))
        logger.debug(
            f"Loaded session state (session_id={session_id}): "
            f"papers={papers_count}, scored={scored_count}, clusters={clusters_count}"
        )

    return SessionState.from_dict(session["state"])


async def save_session_state(request: Request, state: SessionState) -> None:
    """Save session state to request session."""
    # Ensure session is loaded
    await load_session(request)
    session_id = getattr(request.state, "session_id", "unknown")

    # Update session data
    request.session["state"] = state.to_dict()

    logger.debug(
        f"Saved session state (session_id={session_id}): "
        f"papers={len(state.papers)}, scored={len(state.scored_papers)}, "
        f"clusters={len(state.clusters)}"
    )
