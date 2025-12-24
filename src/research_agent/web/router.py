"""FastAPI router for web frontend pages and HTMX endpoints."""

import logging
from datetime import datetime, UTC
from pathlib import Path
from typing import Optional

import markdown
from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, FileResponse
from fastapi.templating import Jinja2Templates

from .state import SessionState, get_session_state, save_session_state
from ..external import get_arxiv_client, get_openalex_client, get_s2_client
from ..embeddings import get_vector_store
from ..features.ranking import PaperScorer
from ..features.clustering import PaperClusterer
from ..features.synthesis import generate_synthesis, find_research_gaps
from ..features.export import (
    export_synthesis_to_markdown,
    export_scored_papers_to_csv,
    export_synthesis_to_pdf,
)
from ..features.agent import generate_clarifying_questions, refine_query
from ..config import get_settings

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
    return templates.TemplateResponse(
        "pages/rank_cluster.html",
        {
            "request": request,
            "state": state,
            "current_page": "rank-cluster",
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

    # Deduplicate by title (simple approach)
    seen_titles = set()
    unique_papers = []
    for paper in all_papers:
        title_lower = paper.title.lower().strip()
        if title_lower not in seen_titles:
            seen_titles.add(title_lower)
            unique_papers.append(paper)

    # Limit results
    state.papers = unique_papers[:limit]

    # Mark step complete if we have papers
    if state.papers:
        state.current_step = 2
        if 1 not in state.completed_steps:
            state.completed_steps.append(1)

    logger.info(f"Saving {len(state.papers)} papers to session")
    await save_session_state(request, state)
    logger.info(f"Session saved successfully")

    return templates.TemplateResponse(
        "components/papers_grid.html",
        {
            "request": request,
            "papers": state.papers,
            "source_status": state.source_status,
            "total_count": len(state.papers),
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
        vector_store.add_papers(paper_ids, abstracts)
        logger.info(f"Stored embeddings for {len(paper_ids)} papers")
    except Exception as e:
        logger.warning(f"Failed to store embeddings: {e}")

    await save_session_state(request, state)

    return templates.TemplateResponse(
        "components/ranked_papers.html",
        {
            "request": request,
            "scored_papers": scored_papers,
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

    return templates.TemplateResponse(
        "components/clusters_grid.html",
        {
            "request": request,
            "clusters": clusters,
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

    # Save selected answers to state for visual persistence
    state.selected_answers = answers

    # Get refined filters using refine_query
    refined = refine_query(state.query, answers)

    # Apply filters to papers
    filtered_papers = list(state.scored_papers)
    original_count = len(filtered_papers)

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

    state.scored_papers = filtered_papers

    # Mark step 3 complete
    if 3 not in state.completed_steps:
        state.completed_steps.append(3)
    state.current_step = 4

    await save_session_state(request, state)

    return HTMLResponse(
        f'<div class="flex items-center gap-3 p-3 bg-green-900/30 border '
        f'border-green-500/50 rounded-lg">'
        f'<span class="material-icons text-green-400">check_circle</span>'
        f'<p class="text-gray-300">Refinements applied. '
        f'{len(filtered_papers)} of {original_count} papers match your criteria.</p>'
        f'</div>'
    )


@router.post("/htmx/generate", response_class=HTMLResponse)
async def htmx_generate_report(request: Request):
    """Generate report and return synthesis/gaps HTML fragment."""
    state = await get_session_state(request)

    if not state.scored_papers:
        return HTMLResponse(
            '<div class="text-red-400">No papers to synthesize.</div>'
        )

    try:
        # Generate synthesis
        synthesis = generate_synthesis(
            state.scored_papers,
            state.clusters,
            state.query,
        )
        state.synthesis = synthesis

        # Find gaps (only takes papers and query, no clusters)
        gaps = find_research_gaps(
            state.scored_papers,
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

    # Add to run history
    state.run_history.insert(
        0,
        {
            "timestamp": datetime.now(UTC).strftime("%Y-%m-%d %H:%M"),
            "query": state.query,
            "papers_count": len(state.scored_papers),
            "clusters_count": len(state.clusters),
            "preview": synthesis[:200] + "..." if len(synthesis) > 200 else synthesis,
        },
    )
    # Keep only last 10 runs
    state.run_history = state.run_history[:10]

    await save_session_state(request, state)

    return templates.TemplateResponse(
        "components/report_content.html",
        {
            "request": request,
            "synthesis": synthesis,
            "gaps": gaps,
        },
    )


@router.post("/htmx/export/{fmt}", response_class=FileResponse)
async def htmx_export(request: Request, fmt: str):
    """Export report in specified format."""
    state = await get_session_state(request)

    if not state.synthesis:
        return HTMLResponse('<div class="text-red-400">No report to export.</div>')

    weights = {
        "relevance": state.weight_rel,
        "recency": state.weight_recency,
        "citations": state.weight_cite,
    }

    if fmt == "md":
        file_path = export_synthesis_to_markdown(
            scored_papers=state.scored_papers,
            clusters=state.clusters,
            query=state.query,
            synthesis=state.synthesis,
            gaps=state.gaps,
            year_min=state.year_min,
            year_max=state.year_max,
            weights=weights,
        )
        return FileResponse(
            path=file_path,
            filename="research_report.md",
            media_type="application/octet-stream",
            content_disposition_type="attachment",
        )
    elif fmt == "csv":
        file_path = export_scored_papers_to_csv(
            scored_papers=state.scored_papers,
            query=state.query,
            year_min=state.year_min,
            year_max=state.year_max,
            weights=weights,
        )
        return FileResponse(
            path=file_path,
            filename="research_papers.csv",
            media_type="application/octet-stream",
            content_disposition_type="attachment",
        )
    elif fmt == "pdf":
        file_path = export_synthesis_to_pdf(
            scored_papers=state.scored_papers,
            clusters=state.clusters,
            query=state.query,
            synthesis=state.synthesis,
            gaps=state.gaps,
            year_min=state.year_min,
            year_max=state.year_max,
            weights=weights,
        )
        if file_path:
            return FileResponse(
                path=file_path,
                filename="research_report.pdf",
                media_type="application/pdf",
                content_disposition_type="attachment",
            )
        return HTMLResponse(
            '<div class="text-yellow-400">PDF export requires markdown-pdf. '
            'Install with: npm install -g markdown-pdf</div>'
        )

    return HTMLResponse(f'<div class="text-red-400">Unknown format: {fmt}</div>')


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
