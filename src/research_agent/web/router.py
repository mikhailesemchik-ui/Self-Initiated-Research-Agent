"""FastAPI router for web frontend pages and HTMX endpoints."""

import logging
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path

import markdown
from fastapi import APIRouter, Form, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from ..config import get_settings
from ..embeddings import get_vector_store
from ..external import get_arxiv_client, get_openalex_client, get_s2_client
from ..features.agent import generate_clarifying_questions, refine_query
from ..features.clustering import PaperClusterer
from ..features.export import (
    export_scored_papers_to_csv,
    export_synthesis_to_markdown,
    export_synthesis_to_pdf,
)
from ..features.ranking import PaperScorer
from ..features.relevance import gate_papers_by_relevance
from ..features.synthesis import find_research_gaps, generate_synthesis
from ..models.cluster import TopicCluster
from ..models.paper import ScoredPaper
from .state import get_session_state, save_session_state

logger = logging.getLogger(__name__)

# Set up templates directory
TEMPLATES_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# Add markdown filter to templates
def render_markdown(text: str) -> str:
    """Convert markdown text to HTML."""
    if not text:
        return ""
    return markdown.markdown(text, extensions=["tables", "fenced_code"])


templates.env.filters["markdown"] = render_markdown

# Create router
router = APIRouter()

# Initialize services
settings = get_settings()


# ============================================================================
# Page Routes (Full HTML)
# ============================================================================


@router.get("/", response_class=RedirectResponse)
async def index():
    """Redirect to search page."""
    return RedirectResponse(url="/search", status_code=302)


@router.get("/search", response_class=HTMLResponse)
async def search_page(request: Request):
    """Render the search page."""
    state = await get_session_state(request)
    return templates.TemplateResponse(
        "pages/search.html",
        {
            "request": request,
            "state": state,
            "current_page": "search",
        },
    )


@router.get("/rank-cluster", response_class=HTMLResponse)
async def rank_cluster_page(request: Request):
    """Render the rank and cluster page."""
    state = await get_session_state(request)
    logger.info(f"Rank-cluster page loaded. Papers in state: {len(state.papers)}")
    # Build paper_id -> title lookup for cluster display
    paper_titles = {p.paper_id: p.title for p in state.scored_papers} if state.scored_papers else {}
    return templates.TemplateResponse(
        "pages/rank_cluster.html",
        {
            "request": request,
            "state": state,
            "current_page": "rank-cluster",
            "paper_titles": paper_titles,
        },
    )


@router.get("/clarify", response_class=HTMLResponse)
async def clarify_page(request: Request):
    """Render the clarify page."""
    state = await get_session_state(request)
    return templates.TemplateResponse(
        "pages/clarify.html",
        {
            "request": request,
            "state": state,
            "current_page": "clarify",
        },
    )


@router.get("/report", response_class=HTMLResponse)
async def report_page(request: Request):
    """Render the report page."""
    state = await get_session_state(request)
    return templates.TemplateResponse(
        "pages/report.html",
        {
            "request": request,
            "state": state,
            "current_page": "report",
        },
    )


@router.get("/about", response_class=HTMLResponse)
async def about_page(request: Request):
    """Render the about page."""
    state = await get_session_state(request)
    return templates.TemplateResponse(
        "pages/about.html",
        {
            "request": request,
            "state": state,
            "current_page": "about",
        },
    )


# ============================================================================
# HTMX Partial Routes (HTML Fragments)
# ============================================================================


@router.post("/htmx/search", response_class=HTMLResponse)
async def htmx_search(
    request: Request,
    query: str = Form(...),
    year_min: int = Form(2020),
    year_max: int = Form(2024),
    limit: int = Form(50),
):
    """Execute search and return papers grid HTML fragment."""
    state = await get_session_state(request)

    # CLEAR ALL DOWNSTREAM - Every search starts fresh pipeline
    # This ensures no stale data persists when user searches again
    logger.info("Clearing all downstream state for new search")
    state.scored_papers = []
    state.clusters = []
    state.clarifying_questions = []
    state.selected_answers = {}
    state.refined_papers = []
    state.synthesis = ""
    state.gaps = ""
    state.report_papers = []
    state.report_clusters = []
    state.completed_steps = []
    state.current_step = 1

    # Update state with search params
    state.query = query
    state.year_min = year_min
    state.year_max = year_max
    state.limit = limit

    # Initialize source status
    state.source_status = {
        "arxiv": "searching...",
        "openalex": "pending",
        "s2": "pending",
    }

    all_papers = []

    # Search arXiv
    try:
        arxiv_client = get_arxiv_client()
        arxiv_papers = await arxiv_client.search(query, max_results=limit)
        arxiv_papers = [p for p in arxiv_papers if year_min <= p.year <= year_max]
        all_papers.extend(arxiv_papers)
        state.source_status["arxiv"] = f"found {len(arxiv_papers)} papers"
    except Exception as e:
        logger.error(f"arXiv search failed: {e}")
        state.source_status["arxiv"] = f"error: {str(e)[:50]}"

    # Search OpenAlex for citations
    openalex_available = False
    openalex_papers = []
    try:
        openalex_client = get_openalex_client()
        openalex_papers = await openalex_client.search(
            query, max_results=limit, year_from=year_min, year_to=year_max
        )
        if openalex_papers:
            openalex_available = True
            state.source_status["openalex"] = f"found {len(openalex_papers)} papers"
        else:
            state.source_status["openalex"] = "no results"
    except Exception as e:
        logger.error(f"OpenAlex search failed: {e}")
        state.source_status["openalex"] = f"unavailable: {str(e)[:30]}"

    # Try S2 as fallback if OpenAlex failed
    s2_papers = []
    if not openalex_available:
        try:
            s2_client = get_s2_client()
            s2_papers = await s2_client.search(
                query, max_results=limit, year_from=year_min, year_to=year_max
            )
            if s2_papers and s2_client._is_available:
                state.source_status["s2"] = f"found {len(s2_papers)} papers (fallback)"
            else:
                state.source_status["s2"] = "unavailable"
        except Exception as e:
            logger.error(f"S2 search failed: {e}")
            state.source_status["s2"] = f"unavailable: {str(e)[:30]}"
    else:
        state.source_status["s2"] = "skipped (OpenAlex available)"

    # Combine papers (use OpenAlex/S2 for citation data)
    citation_papers = openalex_papers if openalex_available else s2_papers
    all_papers.extend(citation_papers)

    # Track raw count before deduplication
    raw_total = len(all_papers)

    # Deduplicate by title, preferring papers with citation data
    # Build a dict to keep the best paper for each title
    papers_by_title = {}
    for paper in all_papers:
        title_lower = paper.title.lower().strip()
        existing = papers_by_title.get(title_lower)
        # Prefer paper with citation data over one without
        if existing is None:
            papers_by_title[title_lower] = paper
        elif paper.citations is not None and existing.citations is None:
            # New paper has citations, existing doesn't - prefer new
            papers_by_title[title_lower] = paper
        elif paper.source in ("openalex", "s2") and existing.source == "arxiv":
            # Prefer citation sources over arxiv
            papers_by_title[title_lower] = paper

    unique_papers = list(papers_by_title.values())
    duplicates_removed = raw_total - len(unique_papers)

    # Limit results
    limited_papers = unique_papers[:limit]
    limit_applied = len(unique_papers) > limit
    state.papers = limited_papers

    # Mark step complete if we have papers
    if state.papers:
        state.current_step = 2
        if 1 not in state.completed_steps:
            state.completed_steps.append(1)

    logger.info(f"Saving {len(state.papers)} papers to session")
    await save_session_state(request, state)
    logger.info("Session saved successfully")

    return templates.TemplateResponse(
        "components/papers_grid.html",
        {
            "request": request,
            "papers": state.papers,
            "source_status": state.source_status,
            "total_count": len(state.papers),
            "raw_total": raw_total,
            "unique_count": len(unique_papers),
            "duplicates_removed": duplicates_removed,
            "limit_applied": limit_applied,
            "limit": limit,
        },
    )


@router.post("/htmx/rank", response_class=HTMLResponse)
async def htmx_rank(
    request: Request,
    weight_rel: float = Form(0.6),
    weight_recency: float = Form(0.2),
    weight_cite: float = Form(0.2),
    top_k: int = Form(30),
    enable_relevance_gate: str = Form(None),
    relevance_hard_threshold: float = Form(0.25),
    relevance_soft_threshold: float = Form(0.45),
):
    """Rank papers and return ranked papers HTML fragment."""
    state = await get_session_state(request)

    if not state.papers:
        return HTMLResponse(
            '<div class="text-red-400">No papers to rank. Please search first.</div>'
        )

    # R5: Clear refined_papers when re-ranking (invalidates Clarify filters)
    # C1: Clear clarifying_questions and selected_answers (need new questions for new ranking)
    # C-03/C-05 FIX: Clear clusters when re-ranking (invalidates stale clusters)
    if state.refined_papers:
        logger.info("Clearing refined_papers due to re-ranking")
        state.refined_papers = []
    if state.clarifying_questions:
        logger.info("Clearing clarifying_questions due to re-ranking")
        state.clarifying_questions = []
        state.selected_answers = {}
    if state.clusters:
        logger.info("Clearing clusters due to re-ranking")
        state.clusters = []

    # Update weights in state
    state.weight_rel = weight_rel
    state.weight_recency = weight_recency
    state.weight_cite = weight_cite
    state.top_k = top_k

    # Update relevance gating settings from form
    # Checkbox sends "true" when checked, None when unchecked
    state.enable_relevance_gate = enable_relevance_gate == "true"
    state.relevance_hard_threshold = relevance_hard_threshold
    state.relevance_soft_threshold = relevance_soft_threshold

    # Rank papers
    scorer = PaperScorer()
    scored_papers = scorer.score_papers(
        papers=state.papers,
        query=state.query,
        weight_rel=weight_rel,
        weight_recency=weight_recency,
        weight_cite=weight_cite,
    )

    # Apply relevance gating to filter off-topic papers
    if state.enable_relevance_gate:
        scored_papers, rejection_log = gate_papers_by_relevance(
            papers=scored_papers,
            query=state.query,
            hard_threshold=state.relevance_hard_threshold,
            soft_threshold=state.relevance_soft_threshold,
        )
        state.rejection_log = rejection_log
        logger.info(
            f"Relevance gate: {len(scored_papers)} papers passed, "
            f"{len(rejection_log)} rejected"
        )

    # Apply top_k limit
    state.scored_papers = scored_papers[:top_k]

    # Store embeddings for clustering (clustering requires embeddings in vector store)
    try:
        vector_store = get_vector_store()
        paper_ids = [p.paper_id for p in state.scored_papers]
        abstracts = [p.abstract for p in state.scored_papers]
        # Include metadata for cluster label generation
        metadatas = [
            {"title": p.title, "abstract": p.abstract}
            for p in state.scored_papers
        ]
        vector_store.add_papers(paper_ids, abstracts, metadatas)
        logger.info(f"Stored embeddings for {len(paper_ids)} papers")
    except Exception as e:
        logger.warning(f"Failed to store embeddings: {e}")

    await save_session_state(request, state)

    return templates.TemplateResponse(
        "components/ranked_papers.html",
        {
            "request": request,
            "scored_papers": state.scored_papers,  # Use sliced list, not full
            "top_k": top_k,
            "enable_oob_update": True,  # Enable OOB swaps only for HTMX responses
            "rejected_count": len(state.rejection_log) if state.rejection_log else 0,
            "relevance_gate_enabled": state.enable_relevance_gate,
        },
    )


@router.post("/htmx/cluster", response_class=HTMLResponse)
async def htmx_cluster(
    request: Request,
    n_clusters: int = Form(0),
):
    """Cluster papers and return clusters HTML fragment."""
    state = await get_session_state(request)

    if not state.scored_papers:
        return HTMLResponse(
            '<div class="text-red-400">No ranked papers. Please rank first.</div>'
        )

    if len(state.scored_papers) < 3:
        return HTMLResponse(
            '<div class="text-yellow-400">Need at least 3 papers to cluster.</div>'
        )

    # Cluster papers
    try:
        clusterer = PaperClusterer()
        paper_ids = [p.paper_id for p in state.scored_papers]
        clusters = clusterer.cluster_papers(
            paper_ids,
            state.query,
            n_clusters if n_clusters > 0 else None,
        )
    except Exception as e:
        logger.error(f"Cluster request failed: {e}")
        return HTMLResponse(
            f'<div class="text-red-400">Clustering failed: {str(e)[:100]}</div>'
        )

    state.clusters = clusters

    # CLEAR DOWNSTREAM OF CLUSTER - Option A consistency
    # Re-clustering invalidates questions, answers, refinements, and report
    logger.info("Clearing downstream of cluster due to re-clustering")
    state.clarifying_questions = []
    state.selected_answers = {}
    state.refined_papers = []
    state.synthesis = ""
    state.gaps = ""
    state.report_papers = []
    state.report_clusters = []

    # Mark step 2 complete
    if clusters:
        state.current_step = 3
        if 2 not in state.completed_steps:
            state.completed_steps.append(2)

    await save_session_state(request, state)

    # Build paper_id -> title lookup for display
    paper_titles = {p.paper_id: p.title for p in state.scored_papers}

    return templates.TemplateResponse(
        "components/clusters_grid.html",
        {
            "request": request,
            "clusters": clusters,
            "paper_titles": paper_titles,
            # C-04 FIX: Pass info for OOB update of clustering button
            "scored_papers_count": len(state.scored_papers),
            "has_clusters": True,  # Just clustered, so always true
            # BUG FIX: Dedicated flag for OOB update - prevents duplicate rendering
            # when clusters_grid.html is included during server-side page load
            "enable_oob_update": True,
        },
    )


@router.get("/htmx/questions", response_class=HTMLResponse)
async def htmx_questions(request: Request):
    """Load clarifying questions and return HTML fragment."""
    state = await get_session_state(request)

    if not state.scored_papers:
        return HTMLResponse(
            '<div class="text-yellow-400">No papers available for questions.</div>'
        )

    # Generate clarifying questions
    questions = generate_clarifying_questions(
        papers=state.scored_papers,
        clusters=state.clusters,
        query=state.query,
    )

    state.clarifying_questions = questions

    # CLEAR DOWNSTREAM OF QUESTIONS - answers/refinements invalidated
    # Regenerating questions means previous answers are no longer valid
    logger.info("Clearing downstream of questions due to regeneration")
    state.selected_answers = {}
    state.refined_papers = []
    state.synthesis = ""
    state.gaps = ""
    state.report_papers = []
    state.report_clusters = []

    await save_session_state(request, state)

    if not questions:
        return HTMLResponse(
            '<div class="text-gray-400 p-4">No clarifying questions needed. '
            'Your search is already well-defined. You can proceed to the report.</div>'
        )

    return templates.TemplateResponse(
        "components/questions.html",
        {
            "request": request,
            "questions": questions,
            "selected_answers": state.selected_answers,
        },
    )


@router.post("/htmx/apply", response_class=HTMLResponse)
async def htmx_apply_refinements(request: Request):
    """Apply refinements based on answers and return status HTML."""
    state = await get_session_state(request)
    form_data = await request.form()

    # Collect answers from form
    answers = {}
    for key, value in form_data.items():
        if key.startswith("q_"):
            # Convert q_year_range to year_range
            clean_key = key[2:]  # Remove 'q_' prefix
            answers[clean_key] = value

    if not answers:
        return HTMLResponse(
            '<div class="text-yellow-400">No answers selected.</div>'
        )

    # Check if we have papers to filter
    if not state.scored_papers:
        return HTMLResponse(
            '<div class="flex items-center gap-3 p-3 bg-yellow-900/30 border '
            'border-yellow-500/50 rounded-lg">'
            '<span class="material-icons text-yellow-400">warning</span>'
            '<p class="text-gray-300">No ranked papers available. '
            'Please <a href="/rank-cluster" class="text-blue-400 underline">'
            'rank papers first</a>.</p></div>'
        )

    # Save selected answers to state for visual persistence
    state.selected_answers = answers

    # Get refined filters using refine_query
    refined = refine_query(state.query, answers)

    # CL-03 FIX: Log baseline paper set for debugging
    logger.info(
        f"Clarify refinements - starting with {len(state.scored_papers)} scored_papers, "
        f"filters: {list(refined.keys())}"
    )

    # Apply filters to get refined paper set for Report
    # Original scored_papers remain intact for Rank & Cluster page
    filtered_papers = list(state.scored_papers)
    original_count = len(state.scored_papers)

    # Track filter effects for debugging
    filter_log = []

    # Apply year filter
    if "year_min" in refined or "year_max" in refined:
        year_min = refined.get("year_min", 1900)
        year_max = refined.get("year_max", 2100)
        before = len(filtered_papers)
        filtered_papers = [
            p for p in filtered_papers if year_min <= p.year <= year_max
        ]
        filter_log.append(f"year({year_min}-{year_max}): {before}→{len(filtered_papers)}")

    # CL-03 FIX: Citation filter - allow papers with no citation data (None)
    # arXiv papers often lack citation counts, so we can't filter them out
    if "min_citations" in refined:
        min_citations = refined["min_citations"]
        before = len(filtered_papers)
        # Count papers with missing citation data
        missing_citations = sum(1 for p in filtered_papers if p.citations is None)
        filtered_papers = [
            p for p in filtered_papers
            if p.citations is None or p.citations >= min_citations
        ]
        filter_log.append(
            f"citations(>={min_citations}): {before}→{len(filtered_papers)} "
            f"({missing_citations} papers have no citation data - kept)"
        )

    # Apply source filter
    if "sources" in refined:
        allowed_sources = refined["sources"]
        before = len(filtered_papers)
        filtered_papers = [
            p for p in filtered_papers if p.source in allowed_sources
        ]
        filter_log.append(f"sources({allowed_sources}): {before}→{len(filtered_papers)}")

    # CL-03 FIX: Topic filter - use keyword matching instead of exact substring
    # Split topic into words and match ANY keyword in title/abstract
    if "topic_filter" in refined:
        topic = refined["topic_filter"].lower()
        # Split into meaningful keywords (3+ chars to avoid noise)
        topic_keywords = [kw for kw in topic.split() if len(kw) >= 3]
        before = len(filtered_papers)

        if topic_keywords:
            matched_keywords = {}  # Track which keywords matched for logging
            new_filtered = []
            for p in filtered_papers:
                title_lower = p.title.lower()
                abstract_lower = (p.abstract or "").lower()
                matching = [
                    kw for kw in topic_keywords
                    if kw in title_lower or kw in abstract_lower
                ]
                if matching:
                    new_filtered.append(p)
                    for kw in matching:
                        matched_keywords[kw] = matched_keywords.get(kw, 0) + 1

            filtered_papers = new_filtered
            filter_log.append(
                f"topic(keywords={topic_keywords}): {before}→{len(filtered_papers)}, "
                f"matched: {matched_keywords}"
            )
        else:
            filter_log.append(f"topic('{topic}'): skipped (no keywords >=3 chars)")

    # Log all filter effects
    for log_entry in filter_log:
        logger.info(f"Clarify filter: {log_entry}")

    # CLEAR REPORT ARTIFACTS - refinements changed
    # Changing filters means previous report is based on different paper set
    logger.info("Clearing report artifacts due to new refinements")
    state.synthesis = ""
    state.gaps = ""
    state.report_papers = []
    state.report_clusters = []

    # Store filtered papers for Report (original scored_papers stay intact)
    state.refined_papers = filtered_papers

    # Mark step 3 complete
    if 3 not in state.completed_steps:
        state.completed_steps.append(3)
    state.current_step = 4

    await save_session_state(request, state)

    matched_count = len(filtered_papers)
    if matched_count == 0:
        return HTMLResponse(
            f'<div class="flex items-center gap-3 p-3 bg-yellow-900/30 border '
            f'border-yellow-500/50 rounded-lg">'
            f'<span class="material-icons text-yellow-400">warning</span>'
            f'<p class="text-gray-300">No papers match your criteria. '
            f'Consider adjusting your filters or <a href="/report" class="text-blue-400 underline">'
            f'generate report with all {original_count} papers</a>.</p>'
            f'</div>'
        )
    else:
        return HTMLResponse(
            f'<div class="flex items-center gap-3 p-3 bg-green-900/30 border '
            f'border-green-500/50 rounded-lg">'
            f'<span class="material-icons text-green-400">check_circle</span>'
            f'<p class="text-gray-300">Refinements applied. '
            f'<strong>{matched_count} of {original_count}</strong> papers match your criteria '
            f'and will be used for synthesis.</p>'
            f'</div>'
        )


@router.post("/htmx/reset-answers", response_class=HTMLResponse)
async def htmx_reset_answers(request: Request):
    """C2: Reset clarify answers and refined papers."""
    state = await get_session_state(request)

    # Clear answers and filtered papers
    state.selected_answers = {}
    state.refined_papers = []

    await save_session_state(request, state)

    return HTMLResponse(
        '<div class="flex items-center gap-3 p-3 bg-blue-900/30 border '
        'border-blue-500/50 rounded-lg">'
        '<span class="material-icons text-blue-400">check_circle</span>'
        '<p class="text-gray-300">Answers reset. Re-select your preferences and apply again.</p>'
        '</div>'
    )


@router.post("/htmx/generate", response_class=HTMLResponse)
async def htmx_generate_report(request: Request):
    """Generate report and return synthesis/gaps HTML fragment."""
    state = await get_session_state(request)

    # P1 DIAGNOSTIC: Log state of paper collections to diagnose desync issues
    scored_count = len(state.scored_papers) if state.scored_papers else 0
    refined_count = len(state.refined_papers) if state.refined_papers else 0
    papers_count = len(state.papers) if state.papers else 0
    logger.info(
        f"Report generation - scored_papers: {scored_count}, "
        f"refined_papers: {refined_count}, papers: {papers_count}"
    )

    # Use refined_papers if Clarify was used, otherwise scored_papers
    papers_for_report = state.refined_papers if state.refined_papers else state.scored_papers
    logger.info(
        f"Papers selected for report: {len(papers_for_report) if papers_for_report else 0} "
        f"(source: {'refined_papers' if state.refined_papers else 'scored_papers'})"
    )

    if not papers_for_report:
        return HTMLResponse(
            '<div class="text-red-400">No papers to synthesize. '
            'Please rank papers first or adjust Clarify filters.</div>'
        )

    # P2: Track if we auto-cluster
    auto_clustered = False
    auto_cluster_count = 0

    # Auto-cluster if we have enough papers but no clusters yet
    if not state.clusters and len(papers_for_report) >= 3:
        try:
            clusterer = PaperClusterer()
            paper_ids = [p.paper_id for p in papers_for_report]
            state.clusters = clusterer.cluster_papers(paper_ids, state.query)
            auto_clustered = True
            auto_cluster_count = len(state.clusters)
            logger.info(f"Auto-clustered into {auto_cluster_count} clusters")
        except Exception as e:
            logger.warning(f"Auto-clustering failed: {e}")
            # Continue without clusters

    try:
        # Generate synthesis using the papers for report
        synthesis = generate_synthesis(
            papers_for_report,
            state.clusters,
            state.query,
        )
        state.synthesis = synthesis

        # Find gaps (only takes papers and query, no clusters)
        gaps = find_research_gaps(
            papers_for_report,
            state.query,
        )
        state.gaps = gaps
    except Exception as e:
        logger.error(f"Generate report failed: {e}")
        return HTMLResponse(
            f'<div class="text-red-400">Report generation failed: {str(e)[:100]}</div>'
        )

    # Mark step 4 complete
    if 4 not in state.completed_steps:
        state.completed_steps.append(4)

    # RP-05 FIX: Track papers/clusters used for this report (for correct export)
    state.report_papers = papers_for_report
    state.report_clusters = state.clusters.copy() if state.clusters else []
    logger.info(
        f"Set report context: {len(state.report_papers)} papers, "
        f"{len(state.report_clusters)} clusters"
    )

    # Add to run history with unique ID for restoration
    # RP-05 FIX: Store papers_data and clusters_data for full context restoration
    # METADATA FIX: Store all export-relevant metadata for consistent exports
    run_id = str(uuid.uuid4())[:8]
    state.run_history.insert(
        0,
        {
            "id": run_id,
            "timestamp": datetime.now(UTC).strftime("%Y-%m-%d %H:%M"),
            "query": state.query,
            "papers_count": len(papers_for_report),
            "clusters_count": len(state.clusters),
            "preview": synthesis[:200] + "..." if len(synthesis) > 200 else synthesis,
            "synthesis": synthesis,
            "gaps": gaps,
            # RP-05 FIX: Store full paper/cluster data for restore
            "papers_data": [p.model_dump(mode="json") for p in papers_for_report],
            "clusters_data": [c.model_dump(mode="json") for c in state.clusters],
            # METADATA FIX: Store all export-relevant metadata
            "year_min": state.year_min,
            "year_max": state.year_max,
            "weight_rel": state.weight_rel,
            "weight_recency": state.weight_recency,
            "weight_cite": state.weight_cite,
        },
    )
    # Keep only last 5 runs (with full content, limit to avoid session bloat)
    state.run_history = state.run_history[:5]
    state.active_report_id = run_id

    await save_session_state(request, state)

    return templates.TemplateResponse(
        "components/report_full.html",
        {
            "request": request,
            "synthesis": synthesis,
            "gaps": gaps,
            "run_history": state.run_history,
            "auto_clustered": auto_clustered,
            "auto_cluster_count": auto_cluster_count,
            "has_export_data": True,  # New reports always have export data
        },
    )


@router.post("/htmx/export/{fmt}", response_class=FileResponse)
async def htmx_export(request: Request, fmt: str):
    """Export report in specified format."""
    state = await get_session_state(request)

    if not state.synthesis:
        return JSONResponse(
            content={"error": "No report to export", "detail": "Generate a report first."},
            status_code=400,
        )

    # Determine export data source based on active report
    # METADATA FIX: Extract ALL fields from active_run - NO fallbacks to state.*
    if state.active_report_id:
        # User has restored a historical report - MUST use that report's data
        active_run = next(
            (r for r in state.run_history if r.get("id") == state.active_report_id),
            None,
        )

        if not active_run:
            # ERROR: Report was pruned from history - do NOT fall back to current state
            logger.error(
                f"Export failed: active_report_id={state.active_report_id} not found in history"
            )
            return JSONResponse(
                content={
                    "error": "Report no longer available",
                    "detail": "The restored report was pruned from history. "
                    "Please generate a new report.",
                },
                status_code=404,
            )

        if "papers_data" not in active_run:
            # ERROR: Legacy run without full data - cannot export correctly
            logger.error(
                f"Export failed: active_report_id={state.active_report_id} "
                "is a legacy run without papers_data"
            )
            return JSONResponse(
                content={
                    "error": "Legacy report format",
                    "detail": "This report was created before full export support. "
                    "Please generate a new report.",
                },
                status_code=409,
            )

        # SUCCESS: Extract ALL data from active_run - NO FALLBACKS to state.*
        export_papers = [ScoredPaper(**p) for p in active_run["papers_data"]]
        export_clusters = [TopicCluster(**c) for c in active_run.get("clusters_data", [])]
        export_query = active_run["query"]
        export_synthesis = active_run["synthesis"]
        export_gaps = active_run["gaps"]
        export_year_min = active_run["year_min"]
        export_year_max = active_run["year_max"]
        export_weight_rel = active_run["weight_rel"]
        export_weight_recency = active_run["weight_recency"]
        export_weight_cite = active_run["weight_cite"]

        logger.info(
            f"Export using restored report {state.active_report_id}: "
            f"{len(export_papers)} papers, query='{export_query[:30]}...'"
        )
    else:
        # No active_report_id - export current pipeline state (latest report)
        export_papers = state.report_papers if state.report_papers else state.scored_papers
        export_clusters = state.report_clusters if state.report_clusters else state.clusters
        export_query = state.query
        export_synthesis = state.synthesis
        export_gaps = state.gaps
        export_year_min = state.year_min
        export_year_max = state.year_max
        export_weight_rel = state.weight_rel
        export_weight_recency = state.weight_recency
        export_weight_cite = state.weight_cite

        logger.info(f"Export using current state: {len(export_papers)} papers")

    if not export_papers:
        return JSONResponse(
            content={
                "error": "No papers to export",
                "detail": "The report has no papers. Please generate a new report.",
            },
            status_code=400,
        )

    if fmt == "md":
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".md", delete=False, encoding="utf-8"
        ) as tmp:
            output_path = tmp.name

        file_path = export_synthesis_to_markdown(
            scored_papers=export_papers,
            clusters=export_clusters,
            query=export_query,
            synthesis=export_synthesis,
            gaps=export_gaps,
            output_path=output_path,
            year_min=export_year_min,
            year_max=export_year_max,
            weight_rel=export_weight_rel,
            weight_recency=export_weight_recency,
            weight_cite=export_weight_cite,
        )
        return FileResponse(
            path=file_path,
            filename="research_report.md",
            media_type="application/octet-stream",
            content_disposition_type="attachment",
        )
    elif fmt == "csv":
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False, encoding="utf-8"
        ) as tmp:
            output_path = tmp.name

        file_path = export_scored_papers_to_csv(
            scored_papers=export_papers,
            output_path=output_path,
            query=export_query,
            year_min=export_year_min,
            year_max=export_year_max,
            weight_rel=export_weight_rel,
            weight_recency=export_weight_recency,
            weight_cite=export_weight_cite,
        )
        return FileResponse(
            path=file_path,
            filename="research_papers.csv",
            media_type="application/octet-stream",
            content_disposition_type="attachment",
        )
    elif fmt == "pdf":
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".pdf", delete=False, encoding="utf-8"
        ) as tmp:
            output_path = tmp.name

        try:
            file_path = export_synthesis_to_pdf(
                scored_papers=export_papers,
                clusters=export_clusters,
                query=export_query,
                synthesis=export_synthesis,
                gaps=export_gaps,
                output_path=output_path,
                year_min=export_year_min,
                year_max=export_year_max,
                weight_rel=export_weight_rel,
                weight_recency=export_weight_recency,
                weight_cite=export_weight_cite,
            )
            return FileResponse(
                path=file_path,
                filename="research_report.pdf",
                media_type="application/pdf",
                content_disposition_type="attachment",
            )
        except Exception as e:
            logger.error(f"PDF export failed: {e}")
            return JSONResponse(
                content={"error": "PDF export failed", "detail": str(e)[:100]},
                status_code=500,
            )

    return JSONResponse(
        content={"error": "Unknown format", "detail": f"Format '{fmt}' is not supported."},
        status_code=400,
    )


@router.post("/htmx/restore/{run_id}", response_class=HTMLResponse)
async def htmx_restore_report(request: Request, run_id: str):
    """Restore a previous report by ID."""
    state = await get_session_state(request)

    # Find the report in history
    report = None
    for run in state.run_history:
        if run.get("id") == run_id:
            report = run
            break

    if not report:
        return HTMLResponse(
            '<div class="text-red-400">Report not found.</div>'
        )

    # Restore synthesis and gaps to current state
    state.synthesis = report.get("synthesis", "")
    state.gaps = report.get("gaps", "")
    state.active_report_id = run_id

    # RP-05/RP-03 FIX: Restore papers and clusters from run_history for correct export
    if "papers_data" in report:
        state.report_papers = [ScoredPaper(**p) for p in report["papers_data"]]
        logger.info(f"Restored {len(state.report_papers)} papers from report history")
    else:
        # Legacy report without papers_data - clear to prevent wrong export
        state.report_papers = []
        logger.warning("Restored report has no papers_data - export will use current session")

    if "clusters_data" in report:
        state.report_clusters = [TopicCluster(**c) for c in report["clusters_data"]]
        logger.info(f"Restored {len(state.report_clusters)} clusters from report history")
    else:
        state.report_clusters = []

    await save_session_state(request, state)

    # Get counts from the restored report for status banner
    papers_count = report.get("papers_count", 0)
    clusters_count = report.get("clusters_count", 0)
    restored_from = report.get("timestamp", "previous run")

    return templates.TemplateResponse(
        "components/report_restored.html",
        {
            "request": request,
            "synthesis": state.synthesis,
            "gaps": state.gaps,
            "run_history": state.run_history,
            "papers_count": papers_count,
            "clusters_count": clusters_count,
            "restored_from": restored_from,
            "is_refined": False,  # Restored reports don't have refinement context
            "total_ranked": papers_count,  # Use same count for restored reports
            "has_export_data": "papers_data" in report,
        },
    )


@router.post("/htmx/reset", response_class=HTMLResponse)
async def htmx_reset(request: Request):
    """Reset session state."""
    state = await get_session_state(request)
    state.reset()
    await save_session_state(request, state)
    return HTMLResponse(
        '<div class="flex items-center gap-3 p-3 bg-blue-900/30 border '
        'border-blue-500/50 rounded-lg">'
        '<span class="material-icons text-blue-400">refresh</span>'
        '<p class="text-gray-300">Session reset. Ready for a new search.</p>'
        '</div>'
    )
