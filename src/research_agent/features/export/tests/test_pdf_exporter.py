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


@patch("subprocess.run")
def test_export_to_pdf_calls_markdown_pdf(mock_run, sample_markdown_file):
    """Test that export_to_pdf calls markdown-pdf command."""
    mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "output.pdf"

        try:
            export_to_pdf(sample_markdown_file, str(output_path))

            mock_run.assert_called_once()
            call_args = mock_run.call_args[0][0]
            assert call_args[0] == "markdown-pdf"
            assert str(output_path) in call_args
        finally:
            Path(sample_markdown_file).unlink(missing_ok=True)


@patch("subprocess.run")
def test_export_to_pdf_creates_parent_directories(mock_run, sample_markdown_file):
    """Test that export_to_pdf creates parent directories."""
    mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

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


@patch("subprocess.run")
def test_export_to_pdf_raises_error_when_markdown_pdf_not_installed(
    mock_run, sample_markdown_file
):
    """Test that export_to_pdf raises error when markdown-pdf is not installed."""
    mock_run.side_effect = FileNotFoundError("markdown-pdf not found")

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "output.pdf"

        try:
            with pytest.raises(RuntimeError) as exc_info:
                export_to_pdf(sample_markdown_file, str(output_path))

            assert "markdown-pdf is not installed" in str(exc_info.value)
        finally:
            Path(sample_markdown_file).unlink(missing_ok=True)


@patch("subprocess.run")
def test_export_to_pdf_raises_error_on_conversion_failure(
    mock_run, sample_markdown_file
):
    """Test that export_to_pdf raises error on conversion failure."""
    from subprocess import CalledProcessError

    mock_run.side_effect = CalledProcessError(
        returncode=1, cmd="markdown-pdf", stderr="Conversion failed"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "output.pdf"

        try:
            with pytest.raises(RuntimeError) as exc_info:
                export_to_pdf(sample_markdown_file, str(output_path))

            assert "PDF conversion failed" in str(exc_info.value)
        finally:
            Path(sample_markdown_file).unlink(missing_ok=True)


@patch("subprocess.run")
@patch(
    "research_agent.features.export.pdf_exporter.export_synthesis_to_markdown"
)
def test_export_synthesis_to_pdf_creates_temp_markdown(
    mock_export_md, mock_run, sample_scored_papers, sample_clusters
):
    """Test that export_synthesis_to_pdf creates temporary markdown."""
    mock_export_md.return_value = "/tmp/temp.md"
    mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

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
        mock_run.assert_called_once()


@patch("subprocess.run")
def test_export_synthesis_to_pdf_returns_pdf_path(
    mock_run, sample_scored_papers, sample_clusters
):
    """Test that export_synthesis_to_pdf returns PDF path."""
    mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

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


@patch("subprocess.run")
def test_export_synthesis_to_pdf_handles_errors(
    mock_run, sample_scored_papers, sample_clusters
):
    """Test that export_synthesis_to_pdf propagates errors."""
    from subprocess import CalledProcessError

    mock_run.side_effect = CalledProcessError(
        returncode=1, cmd="markdown-pdf", stderr="Error"
    )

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
