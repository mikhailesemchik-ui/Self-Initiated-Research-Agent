"""FastAPI router for web frontend pages and HTMX endpoints."""

import logging
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path

import markdown
from fastapi import APIRouter, Form, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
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
from ..features.synthesis import find_research_gaps, generate_synthesis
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
):
    """Rank papers and return ranked papers HTML fragment."""
    state = await get_session_state(request)

    if not state.papers:
        return HTMLResponse(
            '<div class="text-red-400">No papers to rank. Please search first.</div>'
        )

    # Update weights in state
    state.weight_rel = weight_rel
    state.weight_recency = weight_recency
    state.weight_cite = weight_cite
    state.top_k = top_k

    # Rank papers
    scorer = PaperScorer()
    scored_papers = scorer.score_papers(
        papers=state.papers,
        query=state.query,
        weight_rel=weight_rel,
        weight_recency=weight_recency,
        weight_cite=weight_cite,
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
            'Please <a href="/rank-cluster" class="text-blue-400 underline">rank papers first</a>.</p>'
            '</div>'
        )

    # Save selected answers to state for visual persistence
    state.selected_answers = answers

    # Get refined filters using refine_query
    refined = refine_query(state.query, answers)

    # Apply filters to get refined paper set for Report
    # Original scored_papers remain intact for Rank & Cluster page
    filtered_papers = list(state.scored_papers)
    original_count = len(state.scored_papers)

    # Apply year filter
    if "year_min" in refined or "year_max" in refined:
        year_min = refined.get("year_min", 1900)
        year_max = refined.get("year_max", 2100)
        filtered_papers = [
            p for p in filtered_papers if year_min <= p.year <= year_max
        ]

    # Apply citation filter
    if "min_citations" in refined:
        min_citations = refined["min_citations"]
        filtered_papers = [
            p for p in filtered_papers if (p.citations or 0) >= min_citations
        ]

    # Apply source filter
    if "sources" in refined:
        allowed_sources = refined["sources"]
        filtered_papers = [
            p for p in filtered_papers if p.source in allowed_sources
        ]

    # Apply topic filter (search in title/abstract)
    if "topic_filter" in refined:
        topic = refined["topic_filter"].lower()
        filtered_papers = [
            p for p in filtered_papers
            if topic in p.title.lower() or topic in (p.abstract or "").lower()
        ]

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


@router.post("/htmx/generate", response_class=HTMLResponse)
async def htmx_generate_report(request: Request):
    """Generate report and return synthesis/gaps HTML fragment."""
    state = await get_session_state(request)

    # Use refined_papers if Clarify was used, otherwise scored_papers
    papers_for_report = state.refined_papers if state.refined_papers else state.scored_papers

    if not papers_for_report:
        return HTMLResponse(
            '<div class="text-red-400">No papers to synthesize. '
            'Please rank papers first or adjust Clarify filters.</div>'
        )

    # Auto-cluster if we have enough papers but no clusters yet
    if not state.clusters and len(papers_for_report) >= 3:
        try:
            clusterer = PaperClusterer()
            paper_ids = [p.paper_id for p in papers_for_report]
            state.clusters = clusterer.cluster_papers(paper_ids, state.query)
            logger.info(f"Auto-clustered into {len(state.clusters)} clusters")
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

    # Add to run history with unique ID for restoration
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
        },
    )
    # Keep only last 5 runs (with full content, limit to avoid session bloat)
    state.run_history = state.run_history[:5]

    await save_session_state(request, state)

    return templates.TemplateResponse(
        "components/report_full.html",
        {
            "request": request,
            "synthesis": synthesis,
            "gaps": gaps,
            "run_history": state.run_history,
        },
    )


@router.post("/htmx/export/{fmt}", response_class=FileResponse)
async def htmx_export(request: Request, fmt: str):
    """Export report in specified format."""
    state = await get_session_state(request)

    if not state.synthesis:
        return HTMLResponse('<div class="text-red-400">No report to export.</div>')

    if fmt == "md":
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".md", delete=False, encoding="utf-8"
        ) as tmp:
            output_path = tmp.name

        file_path = export_synthesis_to_markdown(
            scored_papers=state.scored_papers,
            clusters=state.clusters,
            query=state.query,
            synthesis=state.synthesis,
            gaps=state.gaps,
            output_path=output_path,
            year_min=state.year_min,
            year_max=state.year_max,
            weight_rel=state.weight_rel,
            weight_recency=state.weight_recency,
            weight_cite=state.weight_cite,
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
            scored_papers=state.scored_papers,
            output_path=output_path,
            query=state.query,
            year_min=state.year_min,
            year_max=state.year_max,
            weight_rel=state.weight_rel,
            weight_recency=state.weight_recency,
            weight_cite=state.weight_cite,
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
                scored_papers=state.scored_papers,
                clusters=state.clusters,
                query=state.query,
                synthesis=state.synthesis,
                gaps=state.gaps,
                output_path=output_path,
                year_min=state.year_min,
                year_max=state.year_max,
                weight_rel=state.weight_rel,
                weight_recency=state.weight_recency,
                weight_cite=state.weight_cite,
            )
            return FileResponse(
                path=file_path,
                filename="research_report.pdf",
                media_type="application/pdf",
                content_disposition_type="attachment",
            )
        except Exception as e:
            logger.error(f"PDF export failed: {e}")
            return HTMLResponse(
                f'<div class="text-red-400">PDF export failed: {str(e)[:100]}</div>'
            )

    return HTMLResponse(f'<div class="text-red-400">Unknown format: {fmt}</div>')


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
