"""Tests for export functionality.

Tests P1-11: Export includes search/ranking parameters in headers.
"""

import os
import tempfile
import pytest

from ....models.paper import ScoredPaper
from ....models.cluster import TopicCluster
from ..csv_exporter import export_scored_papers_to_csv
from ..markdown_exporter import export_synthesis_to_markdown


@pytest.fixture
def sample_scored_papers():
    """Create sample scored papers for export tests."""
    return [
        ScoredPaper(
            paper_id="arxiv:2401.001",
            title="Deep Learning Survey",
            abstract="A comprehensive survey of deep learning methods.",
            year=2024,
            citations=100,
            source="s2",
            query="deep learning",
            rel_score=0.95,
            recency_score=0.96,
            cite_score=0.5,
            total_score=0.88,
            weight_rel=0.6,
            weight_recency=0.2,
            weight_cite=0.2,
        ),
        ScoredPaper(
            paper_id="arxiv:2401.002",
            title="Machine Learning Review",
            abstract="A review of machine learning algorithms.",
            year=2023,
            citations=50,
            source="arxiv",
            query="deep learning",
            rel_score=0.85,
            recency_score=0.92,
            cite_score=0.3,
            total_score=0.78,
            weight_rel=0.6,
            weight_recency=0.2,
            weight_cite=0.2,
        ),
    ]


@pytest.fixture
def sample_clusters():
    """Create sample clusters for export tests."""
    return [
        TopicCluster(
            label="Neural Networks",
            paper_ids=["arxiv:2401.001"],
            query="deep learning",
        ),
        TopicCluster(
            label="Classical ML",
            paper_ids=["arxiv:2401.002"],
            query="deep learning",
        ),
    ]


class TestP11CSVExportParams:
    """Test P1-11: CSV export includes search/ranking parameters."""

    def test_csv_includes_query_in_header(self, sample_scored_papers):
        """Test P1-11: CSV export includes query in header comments."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False
        ) as tmp:
            output_path = tmp.name

        try:
            export_scored_papers_to_csv(
                sample_scored_papers,
                output_path,
                query="deep learning",
            )

            with open(output_path, "r") as f:
                content = f.read()

            assert "# Query: deep learning" in content
        finally:
            os.unlink(output_path)

    def test_csv_includes_year_range_in_header(self, sample_scored_papers):
        """Test P1-11: CSV export includes year range in header."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False
        ) as tmp:
            output_path = tmp.name

        try:
            export_scored_papers_to_csv(
                sample_scored_papers,
                output_path,
                year_min=2020,
                year_max=2024,
            )

            with open(output_path, "r") as f:
                content = f.read()

            assert "# Year Range: 2020 - 2024" in content
        finally:
            os.unlink(output_path)

    def test_csv_includes_weights_in_header(self, sample_scored_papers):
        """Test P1-11: CSV export includes ranking weights in header."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False
        ) as tmp:
            output_path = tmp.name

        try:
            export_scored_papers_to_csv(
                sample_scored_papers,
                output_path,
                weight_rel=0.6,
                weight_recency=0.2,
                weight_cite=0.2,
            )

            with open(output_path, "r") as f:
                content = f.read()

            assert "Relevance=60%" in content
            assert "Recency=20%" in content
            assert "Citations=20%" in content
        finally:
            os.unlink(output_path)

    def test_csv_includes_paper_count(self, sample_scored_papers):
        """Test P1-11: CSV export includes total paper count."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False
        ) as tmp:
            output_path = tmp.name

        try:
            export_scored_papers_to_csv(
                sample_scored_papers,
                output_path,
            )

            with open(output_path, "r") as f:
                content = f.read()

            assert "# Total Papers: 2" in content
        finally:
            os.unlink(output_path)

    def test_csv_contains_all_papers(self, sample_scored_papers):
        """Test that CSV contains all papers from the list."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False
        ) as tmp:
            output_path = tmp.name

        try:
            export_scored_papers_to_csv(
                sample_scored_papers,
                output_path,
            )

            with open(output_path, "r") as f:
                content = f.read()

            # Check for paper titles
            assert "Deep Learning Survey" in content
            assert "Machine Learning Review" in content
        finally:
            os.unlink(output_path)


class TestP11MarkdownExportParams:
    """Test P1-11: Markdown export includes search/ranking parameters."""

    def test_markdown_includes_year_range(self, sample_scored_papers, sample_clusters):
        """Test P1-11: Markdown export includes year range."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".md", delete=False
        ) as tmp:
            output_path = tmp.name

        try:
            export_synthesis_to_markdown(
                sample_scored_papers,
                sample_clusters,
                query="deep learning",
                synthesis="Test synthesis content.",
                gaps="Test gaps content.",
                output_path=output_path,
                year_min=2020,
                year_max=2024,
            )

            with open(output_path, "r") as f:
                content = f.read()

            assert "**Year Range:** 2020 - 2024" in content
        finally:
            os.unlink(output_path)

    def test_markdown_includes_weights(self, sample_scored_papers, sample_clusters):
        """Test P1-11: Markdown export includes ranking weights."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".md", delete=False
        ) as tmp:
            output_path = tmp.name

        try:
            export_synthesis_to_markdown(
                sample_scored_papers,
                sample_clusters,
                query="deep learning",
                synthesis="Test synthesis content.",
                gaps="Test gaps content.",
                output_path=output_path,
                weight_rel=0.6,
                weight_recency=0.2,
                weight_cite=0.2,
            )

            with open(output_path, "r") as f:
                content = f.read()

            assert "**Ranking Weights:**" in content
            assert "Relevance: 60%" in content
            assert "Recency: 20%" in content
            assert "Citations: 20%" in content
        finally:
            os.unlink(output_path)

    def test_markdown_includes_query(self, sample_scored_papers, sample_clusters):
        """Test that markdown includes the query in title."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".md", delete=False
        ) as tmp:
            output_path = tmp.name

        try:
            export_synthesis_to_markdown(
                sample_scored_papers,
                sample_clusters,
                query="deep learning",
                synthesis="Test synthesis.",
                gaps="Test gaps.",
                output_path=output_path,
            )

            with open(output_path, "r") as f:
                content = f.read()

            assert "# Research Report: deep learning" in content
        finally:
            os.unlink(output_path)

    def test_markdown_includes_paper_and_cluster_count(
        self, sample_scored_papers, sample_clusters
    ):
        """Test that markdown includes paper and cluster counts."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".md", delete=False
        ) as tmp:
            output_path = tmp.name

        try:
            export_synthesis_to_markdown(
                sample_scored_papers,
                sample_clusters,
                query="test",
                synthesis="Test synthesis.",
                gaps="Test gaps.",
                output_path=output_path,
            )

            with open(output_path, "r") as f:
                content = f.read()

            assert "**Papers Analyzed:** 2" in content
            assert "**Clusters Found:** 2" in content
        finally:
            os.unlink(output_path)
