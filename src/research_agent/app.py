"""Gradio UI for Research Agent.

This is the main application that combines all features into a user-friendly interface.
"""

import logging
from typing import List, Tuple

import gradio as gr
import pandas as pd

from .embeddings import get_vector_store
from .external import get_arxiv_client, get_s2_client
from .features.agent import generate_clarifying_questions, refine_query
from .features.clustering import get_clusterer
from .features.ranking import get_scorer
from .features.synthesis import find_research_gaps, generate_synthesis
from .models.paper import Paper

logger = logging.getLogger(__name__)

# Global state
app_state = {
    "papers": [],
    "scored_papers": [],
    "clusters": [],
    "report": None,
}


async def search_papers(query: str, year_min: int, year_max: int, limit: int):
    """Search for papers from arXiv and S2."""
    try:
        papers = []

        # Fetch from arXiv
        try:
            arxiv_client = get_arxiv_client()
            arxiv_papers = await arxiv_client.search(
                query=query, max_results=limit, year_from=year_min, year_to=year_max
            )
            papers.extend(arxiv_papers)
        except Exception as e:
            logger.error(f"arXiv search failed: {e}")

        # Fetch from S2
        try:
            s2_client = get_s2_client()
            s2_papers = await s2_client.search(
                query=query, max_results=limit, year_from=year_min, year_to=year_max
            )
            papers.extend(s2_papers)
        except Exception as e:
            logger.error(f"S2 search failed: {e}")

        if not papers:
            return "No papers found.", None

        # Store in vector DB
        vector_store = get_vector_store()
        metadatas = []
        for p in papers:
            metadata = {
                "title": p.title,
                "abstract": p.abstract,
                "source": p.source,
            }
            # Only add non-None values to avoid Chroma errors
            if p.year is not None:
                metadata["year"] = p.year
            if p.url is not None:
                metadata["url"] = p.url
            if p.citations is not None:
                metadata["citations"] = p.citations
            metadatas.append(metadata)

        vector_store.add_papers(
            [p.paper_id for p in papers],
            [p.abstract for p in papers],
            metadatas,
        )

        # Update state
        app_state["papers"] = papers

        # Create DataFrame
        df = pd.DataFrame([{
            "ID": p.paper_id,
            "Title": p.title[:80] + "..." if len(p.title) > 80 else p.title,
            "Year": p.year or "N/A",
            "Citations": p.citations or 0,
            "Source": p.source,
        } for p in papers])

        return f"Found {len(papers)} papers!", df

    except Exception as e:
        logger.exception(f"Search failed: {e}")
        return f"Error: {str(e)}", None


async def rank_papers(query: str, weight_rel: float, weight_recency: float,
                     weight_cite: float, k: int):
    """Rank papers using weighted scoring."""
    try:
        papers = app_state.get("papers", [])
        if not papers:
            return "No papers to rank. Please search first.", None, ""

        scorer = get_scorer()
        scored_papers = scorer.score_papers(
            papers, query=query,
            weight_rel=weight_rel, weight_recency=weight_recency, weight_cite=weight_cite
        )

        # Store scored papers
        app_state["scored_papers"] = scored_papers[:k]

        # Create DataFrame
        df = pd.DataFrame([{
            "Rank": i + 1,
            "Title": p.title[:60] + "..." if len(p.title) > 60 else p.title,
            "Total Score": f"{p.total_score:.3f}",
            "Rel": f"{p.rel_score:.3f}",
            "Recency": f"{p.recency_score:.3f}",
            "Citations": f"{p.cite_score:.3f}",
        } for i, p in enumerate(scored_papers[:k])])

        return f"Ranked {len(scored_papers)} papers. Showing top {k}.", df, ""

    except Exception as e:
        logger.exception(f"Ranking failed: {e}")
        return f"Error: {str(e)}", None, ""


async def cluster_papers(query: str, n_clusters: int):
    """Cluster papers using k-means."""
    try:
        papers = app_state.get("papers", [])
        if not papers:
            return "No papers to cluster. Please search first."

        clusterer = get_clusterer()
        paper_ids = [p.paper_id for p in papers]
        clusters = clusterer.cluster_papers(
            paper_ids, query=query, n_clusters=n_clusters if n_clusters > 0 else None
        )

        app_state["clusters"] = clusters

        # Create cluster summary
        cluster_text = f"### Clustering Results\n\n**{len(clusters)} clusters found:**\n\n"
        for i, cluster in enumerate(clusters, 1):
            cluster_text += f"{i}. **{cluster.label}** ({len(cluster.paper_ids)} papers)\n"

        return cluster_text

    except Exception as e:
        logger.exception(f"Clustering failed: {e}")
        return f"Error: {str(e)}"


async def generate_report_ui(query: str):
    """Generate synthesis report."""
    try:
        scored_papers = app_state.get("scored_papers", [])
        clusters = app_state.get("clusters", [])

        if not scored_papers:
            return "No papers to analyze. Please rank papers first.", ""

        # Generate synthesis
        synthesis_md = generate_synthesis(scored_papers, clusters, query)

        # Find gaps
        gaps_md = find_research_gaps(scored_papers, query)

        # Generate clarifying questions
        questions = generate_clarifying_questions(scored_papers, clusters, query)
        app_state["clarifying_questions"] = questions

        return synthesis_md, gaps_md

    except Exception as e:
        logger.exception(f"Report generation failed: {e}")
        return f"Error: {str(e)}", ""


def show_clarifying_questions():
    """Display clarifying questions."""
    questions = app_state.get("clarifying_questions", [])
    if not questions:
        return "No questions available. Generate a report first."

    q_text = "### Clarifying Questions\n\nAnswer these to refine your search:\n\n"
    for i, q in enumerate(questions, 1):
        q_text += f"{i}. **{q['question']}**\n"
        q_text += f"   Options: {', '.join(q['options'])}\n\n"

    return q_text


async def check_s2_availability():
    """Check if S2 is available."""
    try:
        s2_client = get_s2_client()
        available = await s2_client.check_availability()
        if available:
            return "✅ Semantic Scholar API is **available**"
        else:
            return "⚠️ Semantic Scholar API is **unavailable** - using arXiv only"
    except Exception as e:
        return f"❌ S2 check failed: {str(e)}"


# Create Gradio Interface
with gr.Blocks(title="Research Agent", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🔬 Research Agent")
    gr.Markdown("Discover, rank, cluster, and synthesize research papers")

    with gr.Tabs():
        # Tab 1: Search
        with gr.Tab("🔍 Search"):
            gr.Markdown("### Search for Papers")
            with gr.Row():
                search_query = gr.Textbox(label="Query", placeholder="machine learning")
                year_min = gr.Number(label="Year Min", value=2020, precision=0)
                year_max = gr.Number(label="Year Max", value=2024, precision=0)
                limit = gr.Number(label="Limit", value=50, precision=0)

            search_btn = gr.Button("🔍 Discover Papers", variant="primary")
            search_status = gr.Textbox(label="Status", interactive=False)
            search_results = gr.Dataframe(label="Papers Found")

            search_btn.click(
                fn=search_papers,
                inputs=[search_query, year_min, year_max, limit],
                outputs=[search_status, search_results]
            )

        # Tab 2: Ranking & Clustering
        with gr.Tab("📊 Rank & Cluster"):
            gr.Markdown("### Rank Papers by Relevance")
            with gr.Row():
                rank_query = gr.Textbox(label="Query", placeholder="machine learning")
                k = gr.Number(label="Top K Papers", value=30, precision=0)

            with gr.Row():
                weight_rel = gr.Slider(0, 1, value=0.6, label="Relevance Weight")
                weight_recency = gr.Slider(0, 1, value=0.2, label="Recency Weight")
                weight_cite = gr.Slider(0, 1, value=0.2, label="Citation Weight")

            rank_btn = gr.Button("📊 Rank Papers", variant="primary")
            rank_status = gr.Textbox(label="Status", interactive=False)
            rank_results = gr.Dataframe(label="Ranked Papers")

            gr.Markdown("### Cluster Papers by Topic")
            n_clusters = gr.Number(label="Number of Clusters (0 = auto)", value=0, precision=0)
            cluster_btn = gr.Button("🎯 Cluster Papers", variant="primary")
            cluster_results = gr.Markdown()

            rank_btn.click(
                fn=rank_papers,
                inputs=[rank_query, weight_rel, weight_recency, weight_cite, k],
                outputs=[rank_status, rank_results, cluster_results]
            )

            cluster_btn.click(
                fn=cluster_papers,
                inputs=[rank_query, n_clusters],
                outputs=[cluster_results]
            )

        # Tab 3: Report
        with gr.Tab("📄 Report"):
            gr.Markdown("### Generate Research Synthesis")
            report_query = gr.Textbox(label="Query", placeholder="machine learning")
            report_btn = gr.Button("📄 Generate Report", variant="primary")

            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### Synthesis")
                    synthesis_output = gr.Markdown()
                with gr.Column():
                    gr.Markdown("#### Research Gaps")
                    gaps_output = gr.Markdown()

            report_btn.click(
                fn=generate_report_ui,
                inputs=[report_query],
                outputs=[synthesis_output, gaps_output]
            )

        # Tab 4: Clarify
        with gr.Tab("❓ Clarify"):
            gr.Markdown("### Clarifying Questions")
            gr.Markdown("Answer these questions to refine your search")

            show_questions_btn = gr.Button("Show Questions")
            questions_display = gr.Markdown()

            show_questions_btn.click(
                fn=show_clarifying_questions,
                outputs=[questions_display]
            )

        # Tab 5: About
        with gr.Tab("ℹ️ About"):
            gr.Markdown("### Research Agent Status")

            s2_status_btn = gr.Button("Check S2 Availability")
            s2_status = gr.Markdown()

            gr.Markdown("""
            ### Features
            - **Search**: Fetch papers from arXiv and Semantic Scholar
            - **Rank**: Score papers using weighted relevance, recency, and citations
            - **Cluster**: Group papers by topic using k-means
            - **Report**: Generate synthesis and identify research gaps
            - **Clarify**: Answer questions to refine your search

            ### Tech Stack
            - Embeddings: SentenceTransformers (bge-small-en-v1.5)
            - Vector Store: Chroma
            - APIs: arXiv, Semantic Scholar
            - UI: Gradio
            """)

            s2_status_btn.click(
                fn=check_s2_availability,
                outputs=[s2_status]
            )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
