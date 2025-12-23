"""Tests for PDF exporter."""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from ....models.cluster import TopicCluster
from ....models.paper import ScoredPaper
from ..pdf_exporter import export_synthesis_to_pdf, export_to_pdf


@pytest.fixture
def sample_markdown_file():
    """Create a temporary markdown file."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".md", delete=False, encoding="utf-8"
    ) as f:
        f.write("# Test Report\n\nThis is a test.")
        return f.name


@pytest.fixture
def sample_scored_papers():
    """Provide sample scored papers."""
    return [
        ScoredPaper(
            paper_id="paper1",
            title="Test Paper",
            abstract="Abstract",
            year=2023,
            citations=100,
            url="https://example.com",
            source="arxiv",
            query="test",
            rel_score=0.9,
            recency_score=0.8,
            cite_score=0.7,
            total_score=0.85,
        )
    ]


@pytest.fixture
def sample_clusters():
    """Provide sample clusters."""
    return [
        TopicCluster(
            cluster_id="cluster1",
            label="Test Cluster",
            paper_ids=["paper1"],
            query="test",
        )
    ]


@patch("research_agent.features.export.pdf_exporter.MarkdownPdf")
def test_export_to_pdf_uses_markdown_pdf_library(mock_pdf_class, sample_markdown_file):
    """Test that export_to_pdf uses the markdown_pdf library."""
    mock_pdf_instance = MagicMock()
    mock_pdf_class.return_value = mock_pdf_instance

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "output.pdf"

        try:
            export_to_pdf(sample_markdown_file, str(output_path))

            mock_pdf_class.assert_called_once_with(toc_level=3)
            mock_pdf_instance.add_section.assert_called_once()
            mock_pdf_instance.save.assert_called_once_with(str(output_path))
        finally:
            Path(sample_markdown_file).unlink(missing_ok=True)


@patch("research_agent.features.export.pdf_exporter.MarkdownPdf")
def test_export_to_pdf_creates_parent_directories(mock_pdf_class, sample_markdown_file):
    """Test that export_to_pdf creates parent directories."""
    mock_pdf_instance = MagicMock()
    mock_pdf_class.return_value = mock_pdf_instance

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "reports" / "2024" / "output.pdf"

        try:
            export_to_pdf(sample_markdown_file, str(output_path))

            assert output_path.parent.exists()
        finally:
            Path(sample_markdown_file).unlink(missing_ok=True)


def test_export_to_pdf_raises_error_for_missing_markdown():
    """Test that export_to_pdf raises error for missing markdown file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "output.pdf"

        with pytest.raises(FileNotFoundError):
            export_to_pdf("nonexistent.md", str(output_path))


@patch("research_agent.features.export.pdf_exporter.MarkdownPdf")
def test_export_to_pdf_raises_error_on_conversion_failure(
    mock_pdf_class, sample_markdown_file
):
    """Test that export_to_pdf raises error on conversion failure."""
    mock_pdf_instance = MagicMock()
    mock_pdf_instance.save.side_effect = Exception("PDF generation failed")
    mock_pdf_class.return_value = mock_pdf_instance

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "output.pdf"

        try:
            with pytest.raises(RuntimeError) as exc_info:
                export_to_pdf(sample_markdown_file, str(output_path))

            assert "PDF conversion failed" in str(exc_info.value)
        finally:
            Path(sample_markdown_file).unlink(missing_ok=True)


@patch("research_agent.features.export.pdf_exporter.export_to_pdf")
@patch("research_agent.features.export.pdf_exporter.export_synthesis_to_markdown")
def test_export_synthesis_to_pdf_creates_temp_markdown(
    mock_export_md, mock_export_pdf, sample_scored_papers, sample_clusters
):
    """Test that export_synthesis_to_pdf creates temporary markdown."""
    mock_export_pdf.return_value = "/tmp/output.pdf"

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "output.pdf"

        export_synthesis_to_pdf(
            scored_papers=sample_scored_papers,
            clusters=sample_clusters,
            query="test",
            synthesis="# Synthesis",
            gaps="# Gaps",
            output_path=str(output_path),
        )

        mock_export_md.assert_called_once()
        mock_export_pdf.assert_called_once()


@patch("research_agent.features.export.pdf_exporter.MarkdownPdf")
def test_export_synthesis_to_pdf_returns_pdf_path(
    mock_pdf_class, sample_scored_papers, sample_clusters
):
    """Test that export_synthesis_to_pdf returns PDF path."""
    mock_pdf_instance = MagicMock()
    mock_pdf_class.return_value = mock_pdf_instance

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "output.pdf"

        result = export_synthesis_to_pdf(
            scored_papers=sample_scored_papers,
            clusters=sample_clusters,
            query="test",
            synthesis="# Synthesis",
            gaps="# Gaps",
            output_path=str(output_path),
        )

        # Should return absolute path to PDF
        assert result == str(output_path.absolute())


@patch("research_agent.features.export.pdf_exporter.MarkdownPdf")
def test_export_synthesis_to_pdf_handles_errors(
    mock_pdf_class, sample_scored_papers, sample_clusters
):
    """Test that export_synthesis_to_pdf propagates errors."""
    mock_pdf_instance = MagicMock()
    mock_pdf_instance.save.side_effect = Exception("PDF error")
    mock_pdf_class.return_value = mock_pdf_instance

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "output.pdf"

        with pytest.raises(RuntimeError) as exc_info:
            export_synthesis_to_pdf(
                scored_papers=sample_scored_papers,
                clusters=sample_clusters,
                query="test",
                synthesis="# Synthesis",
                gaps="# Gaps",
                output_path=str(output_path),
            )

        assert "PDF conversion failed" in str(exc_info.value)


@patch("research_agent.features.export.pdf_exporter.MarkdownPdf")
def test_export_synthesis_to_pdf_passes_params(
    mock_pdf_class, sample_scored_papers, sample_clusters
):
    """Test that export_synthesis_to_pdf passes search/ranking params."""
    mock_pdf_instance = MagicMock()
    mock_pdf_class.return_value = mock_pdf_instance

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "output.pdf"

        result = export_synthesis_to_pdf(
            scored_papers=sample_scored_papers,
            clusters=sample_clusters,
            query="test",
            synthesis="# Synthesis",
            gaps="# Gaps",
            output_path=str(output_path),
            year_min=2020,
            year_max=2024,
            weight_rel=0.6,
            weight_recency=0.2,
            weight_cite=0.2,
        )

        # PDF should be created successfully
        assert result == str(output_path.absolute())
        mock_pdf_instance.save.assert_called_once()
