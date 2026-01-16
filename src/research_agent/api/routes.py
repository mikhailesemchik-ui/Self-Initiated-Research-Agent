"""FastAPI routes for research agent API."""

import logging

from fastapi import APIRouter, HTTPException, status

from ..embeddings import get_vector_store
from ..external import get_arxiv_client, get_s2_client
from ..features.agent import generate_clarifying_questions
from ..features.clustering import get_clusterer
from ..features.ranking import get_scorer
from ..features.synthesis import find_research_gaps, generate_synthesis
from ..models.paper import Paper
from ..models.report import ResearchReport
from ..models.requests import (
    ClusterRequest,
    ClusterResponse,
    RankRequest,
    RankResponse,
    ReportRequest,
    SearchRequest,
    SearchResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["research"])


@router.post(
    "/search",
    response_model=SearchResponse,
    status_code=status.HTTP_200_OK,
    summary="Search for papers",
    description="Fetch papers from arXiv and Semantic Scholar",
)
async def search_papers(request: SearchRequest) -> SearchResponse:
    """
    Search for papers from arXiv and S2.

    Fetches papers, embeds abstracts, and stores in vector database.

    Args:
        request: Search request with query, years, limit

    Returns:
        SearchResponse: List of fetched papers

    Raises:
        HTTPException: If search fails
    """
    try:
        logger.info(f"Searching for: {request.query}")

        papers = []

        # Fetch from arXiv
        try:
            arxiv_client = get_arxiv_client()
            arxiv_papers = await arxiv_client.search(
                query=request.query,
                max_results=request.limit,
                start_year=request.years[0] if request.years else None,
                end_year=request.years[-1] if request.years else None,
            )
            papers.extend(arxiv_papers)
            logger.info(f"Fetched {len(arxiv_papers)} papers from arXiv")
        except Exception as e:
            logger.error(f"arXiv search failed: {e}")
            # Continue with S2

        # Fetch from S2
        try:
            s2_client = get_s2_client()
            s2_papers = await s2_client.search(
                query=request.query,
                limit=request.limit,
                year_min=request.years[0] if request.years else None,
                year_max=request.years[-1] if request.years else None,
            )
            papers.extend(s2_papers)
            logger.info(f"Fetched {len(s2_papers)} papers from S2")
        except Exception as e:
            logger.error(f"S2 search failed: {e}")

        if not papers:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No papers found for the given query",
            )

        # Embed and store papers
        try:
            vector_store = get_vector_store()
            paper_ids = [p.paper_id for p in papers]
            abstracts = [p.abstract for p in papers]
            metadatas = [{"title": p.title, "abstract": p.abstract} for p in papers]

            vector_store.add_papers(paper_ids, abstracts, metadatas)
            logger.info(f"Stored {len(papers)} papers in vector store")
        except Exception as e:
            logger.error(f"Vector store failed: {e}")
            # Continue without embeddings

        logger.info(f"Search complete: {len(papers)} papers found")
        return SearchResponse(
            papers=papers,
            count=len(papers),
            query=request.query,
            sources=["arxiv", "s2"],
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Search failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Search failed: {str(e)}",
        ) from e


@router.post(
    "/rank",
    response_model=RankResponse,
    status_code=status.HTTP_200_OK,
    summary="Rank papers",
    description="Compute weighted scores for papers",
)
async def rank_papers(request: RankRequest) -> RankResponse:
    """
    Rank papers using weighted scoring.

    Args:
        request: Rank request with query, paper IDs, weights, k

    Returns:
        RankResponse: Top k scored papers

    Raises:
        HTTPException: If ranking fails
    """
    try:
        logger.info(f"Ranking {len(request.paper_ids)} papers")

        # Get papers from vector store or reconstruct
        vector_store = get_vector_store()
        papers = []

        for paper_id in request.paper_ids:
            metadata = vector_store.get_metadata(paper_id)
            if metadata:
                # Reconstruct Paper from metadata
                paper = Paper(
                    paper_id=paper_id,
                    title=metadata.get("title", ""),
                    abstract=metadata.get("abstract", ""),
                    year=metadata.get("year"),
                    url=metadata.get("url"),
                    citations=metadata.get("citations"),
                    source=metadata.get("source", "unknown"),
                )
                papers.append(paper)

        if not papers:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No papers found for the given IDs",
            )

        # Score papers
        scorer = get_scorer()
        scored_papers = scorer.score_papers(
            papers,
            query=request.query,
            weight_rel=request.weights.rel,
            weight_recency=request.weights.recency,
            weight_cite=request.weights.cite,
        )

        # Return top k
        top_papers = scored_papers[: request.k]

        logger.info(f"Ranked {len(scored_papers)} papers, returning top {len(top_papers)}")
        return RankResponse(
            scored_papers=top_papers,
            count=len(top_papers),
            weights_used={
                "rel": request.weights.rel,
                "recency": request.weights.recency,
                "cite": request.weights.cite,
            },
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Ranking failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ranking failed: {str(e)}",
        ) from e


@router.post(
    "/cluster",
    response_model=ClusterResponse,
    status_code=status.HTTP_200_OK,
    summary="Cluster papers",
    description="K-means clustering on paper embeddings",
)
async def cluster_papers(request: ClusterRequest) -> ClusterResponse:
    """
    Cluster papers using k-means.

    Args:
        request: Cluster request with paper IDs, n clusters

    Returns:
        ClusterResponse: List of topic clusters

    Raises:
        HTTPException: If clustering fails
    """
    try:
        logger.info(f"Clustering {len(request.paper_ids)} papers")

        clusterer = get_clusterer()
        clusters = clusterer.cluster_papers(
            request.paper_ids,
            query=request.query,
            n_clusters=request.n,
        )

        logger.info(f"Created {len(clusters)} clusters")
        return ClusterResponse(clusters=clusters, count=len(clusters))

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except Exception as e:
        logger.exception(f"Clustering failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Clustering failed: {str(e)}",
        ) from e


@router.post(
    "/report",
    response_model=ResearchReport,
    status_code=status.HTTP_200_OK,
    summary="Generate research report",
    description="Generate synthesis and gaps analysis",
)
async def generate_report(request: ReportRequest) -> ResearchReport:
    """
    Generate research synthesis report.

    Args:
        request: Report request with query, paper IDs, weights

    Returns:
        ResearchReport: Complete research report

    Raises:
        HTTPException: If report generation fails
    """
    try:
        logger.info(f"Generating report for {len(request.paper_ids)} papers")

        # Get papers
        vector_store = get_vector_store()
        papers = []

        for paper_id in request.paper_ids:
            metadata = vector_store.get_metadata(paper_id)
            if metadata:
                paper = Paper(
                    paper_id=paper_id,
                    title=metadata.get("title", ""),
                    abstract=metadata.get("abstract", ""),
                    year=metadata.get("year"),
                    url=metadata.get("url"),
                    citations=metadata.get("citations"),
                    source=metadata.get("source", "unknown"),
                )
                papers.append(paper)

        if not papers:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No papers found for the given IDs",
            )

        # Rank papers
        scorer = get_scorer()
        scored_papers = scorer.score_papers(
            papers,
            query=request.query,
            weight_rel=request.weights.rel,
            weight_recency=request.weights.recency,
            weight_cite=request.weights.cite,
        )

        # Cluster papers
        clusterer = get_clusterer()
        clusters = clusterer.cluster_papers(
            request.paper_ids,
            query=request.query,
        )

        # Generate synthesis
        synthesis_md = generate_synthesis(scored_papers, clusters, request.query)

        # Find gaps
        gaps_md = find_research_gaps(scored_papers, request.query)

        # Generate clarifying questions
        questions = generate_clarifying_questions(scored_papers, clusters, request.query)

        # Create report
        report = ResearchReport(
            query=request.query,
            synthesis_md=synthesis_md,
            gaps_md=gaps_md,
            paper_ids=request.paper_ids,
            cluster_ids=[c.cluster_id for c in clusters],
            weight_rel=request.weights.rel,
            weight_recency=request.weights.recency,
            weight_cite=request.weights.cite,
            clarifying_questions=questions,
        )

        logger.info(f"Generated report for query: {request.query}")
        return report

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Report generation failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Report generation failed: {str(e)}",
        ) from e


@router.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}
