"""Tests for markdown exporter."""

import tempfile
from pathlib import Path

import pytest

from ....models.cluster import TopicCluster
from ....models.paper import ScoredPaper
from ..markdown_exporter import export_synthesis_to_markdown


@pytest.fixture
def sample_scored_papers():
    """Provide sample scored papers."""
    return [
        ScoredPaper(
            paper_id="paper1",
            title="Machine Learning for Computer Vision",
            abstract="This paper discusses ML applications in computer vision.",
            year=2023,
            citations=100,
            url="https://example.com/paper1",
            source="arxiv",
            query="machine learning",
            rel_score=0.9,
            recency_score=0.8,
            cite_score=0.7,
            total_score=0.85,
        ),
        ScoredPaper(
            paper_id="paper2",
            title="Deep Learning Advances",
            abstract="Recent advances in deep learning techniques.",
            year=2022,
            citations=50,
            url="https://example.com/paper2",
            source="s2",
            query="machine learning",
            rel_score=0.8,
            recency_score=0.7,
            cite_score=0.6,
            total_score=0.75,
        ),
    ]


@pytest.fixture
def sample_clusters():
    """Provide sample clusters."""
    return [
        TopicCluster(
            cluster_id="cluster1",
            label="Computer Vision",
            paper_ids=["paper1"],
            query="machine learning",
        ),
        TopicCluster(
            cluster_id="cluster2",
            label="Deep Learning",
            paper_ids=["paper2"],
            query="machine learning",
        ),
    ]


def test_export_synthesis_to_markdown_creates_file(
    sample_scored_papers, sample_clusters
):
    """Test that markdown export creates a file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "report.md"

        result = export_synthesis_to_markdown(
            scored_papers=sample_scored_papers,
            clusters=sample_clusters,
            query="machine learning",
            synthesis="# Key Findings\n\nThis is the synthesis.",
            gaps="# Research Gaps\n\nThese are the gaps.",
            output_path=str(output_path),
        )

        assert Path(result).exists()
        assert Path(result).suffix == ".md"


def test_export_synthesis_to_markdown_contains_query(
    sample_scored_papers, sample_clusters
):
    """Test that exported markdown contains the query."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "report.md"

        result = export_synthesis_to_markdown(
            scored_papers=sample_scored_papers,
            clusters=sample_clusters,
            query="machine learning",
            synthesis="# Key Findings",
            gaps="# Research Gaps",
            output_path=str(output_path),
        )

        content = Path(result).read_text(encoding="utf-8")
        assert "machine learning" in content


def test_export_synthesis_to_markdown_contains_synthesis(
    sample_scored_papers, sample_clusters
):
    """Test that exported markdown contains synthesis content."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "report.md"

        synthesis = "# Key Findings\n\nThis is the synthesis content."

        result = export_synthesis_to_markdown(
            scored_papers=sample_scored_papers,
            clusters=sample_clusters,
            query="machine learning",
            synthesis=synthesis,
            gaps="# Research Gaps",
            output_path=str(output_path),
        )

        content = Path(result).read_text(encoding="utf-8")
        assert "This is the synthesis content." in content


def test_export_synthesis_to_markdown_contains_gaps(
    sample_scored_papers, sample_clusters
):
    """Test that exported markdown contains research gaps."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "report.md"

        gaps = "# Research Gaps\n\nThese are the identified gaps."

        result = export_synthesis_to_markdown(
            scored_papers=sample_scored_papers,
            clusters=sample_clusters,
            query="machine learning",
            synthesis="# Key Findings",
            gaps=gaps,
            output_path=str(output_path),
        )

        content = Path(result).read_text(encoding="utf-8")
        assert "These are the identified gaps." in content


def test_export_synthesis_to_markdown_contains_top_papers(
    sample_scored_papers, sample_clusters
):
    """Test that exported markdown contains top papers section."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "report.md"

        result = export_synthesis_to_markdown(
            scored_papers=sample_scored_papers,
            clusters=sample_clusters,
            query="machine learning",
            synthesis="# Key Findings",
            gaps="# Research Gaps",
            output_path=str(output_path),
        )

        content = Path(result).read_text(encoding="utf-8")
        assert "Machine Learning for Computer Vision" in content
        assert "https://example.com/paper1" in content


def test_export_synthesis_to_markdown_creates_parent_directories(
    sample_scored_papers, sample_clusters
):
    """Test that export creates parent directories if they don't exist."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "reports" / "2024" / "report.md"

        result = export_synthesis_to_markdown(
            scored_papers=sample_scored_papers,
            clusters=sample_clusters,
            query="machine learning",
            synthesis="# Key Findings",
            gaps="# Research Gaps",
            output_path=str(output_path),
        )

        assert Path(result).exists()
        assert Path(result).parent.name == "2024"


def test_export_synthesis_to_markdown_limits_top_papers_to_10(
    sample_clusters,
):
    """Test that export limits top papers to 10."""
    # Create 15 papers
    papers = [
        ScoredPaper(
            paper_id=f"paper{i}",
            title=f"Paper {i}",
            abstract="Abstract",
            year=2023,
            citations=100 - i,
            url=f"https://example.com/paper{i}",
            source="arxiv",
            query="test",
            rel_score=0.9,
            recency_score=0.8,
            cite_score=0.7,
            total_score=0.85 - (i * 0.01),
        )
        for i in range(15)
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "report.md"

        result = export_synthesis_to_markdown(
            scored_papers=papers,
            clusters=sample_clusters,
            query="test",
            synthesis="# Key Findings",
            gaps="# Research Gaps",
            output_path=str(output_path),
        )

        content = Path(result).read_text(encoding="utf-8")

        # First 10 should be present
        assert "Paper 0" in content
        assert "Paper 9" in content

        # 11th and beyond should not be present
        assert "Paper 10" not in content
        assert "Paper 14" not in content
