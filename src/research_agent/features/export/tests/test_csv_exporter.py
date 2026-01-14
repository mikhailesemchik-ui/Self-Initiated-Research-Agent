"""Tests for CSV exporter."""

import csv
import tempfile
from pathlib import Path

import pytest

from ....models.paper import Paper, ScoredPaper
from ..csv_exporter import export_papers_to_csv, export_scored_papers_to_csv


@pytest.fixture
def sample_papers():
    """Provide sample papers."""
    return [
        Paper(
            paper_id="paper1",
            title="Machine Learning Basics",
            abstract="An introduction to machine learning.",
            year=2023,
            citations=100,
            url="https://example.com/paper1",
            source="arxiv",
        ),
        Paper(
            paper_id="paper2",
            title="Deep Learning Advanced",
            abstract="Advanced deep learning techniques.",
            year=2022,
            citations=50,
            url="https://example.com/paper2",
            source="s2",
        ),
    ]


@pytest.fixture
def sample_scored_papers():
    """Provide sample scored papers."""
    return [
        ScoredPaper(
            paper_id="paper1",
            title="Machine Learning Basics",
            abstract="An introduction to machine learning.",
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
            title="Deep Learning Advanced",
            abstract="Advanced deep learning techniques.",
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


def test_export_papers_to_csv_creates_file(sample_papers):
    """Test that CSV export creates a file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "papers.csv"

        result = export_papers_to_csv(sample_papers, str(output_path))

        assert Path(result).exists()
        assert Path(result).suffix == ".csv"


def test_export_papers_to_csv_contains_headers(sample_papers):
    """Test that CSV contains correct headers."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "papers.csv"

        result = export_papers_to_csv(sample_papers, str(output_path))

        with open(result, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames

        assert "paper_id" in headers
        assert "title" in headers
        assert "abstract" in headers
        assert "year" in headers
        assert "citations" in headers


def test_export_papers_to_csv_contains_paper_data(sample_papers):
    """Test that CSV contains paper data."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "papers.csv"

        result = export_papers_to_csv(sample_papers, str(output_path))

        with open(result, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        assert len(rows) == 2
        assert rows[0]["title"] == "Machine Learning Basics"
        assert rows[0]["year"] == "2023"
        assert rows[1]["title"] == "Deep Learning Advanced"


def test_export_papers_to_csv_creates_parent_directories(sample_papers):
    """Test that export creates parent directories."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "exports" / "csv" / "papers.csv"

        result = export_papers_to_csv(sample_papers, str(output_path))

        assert Path(result).exists()
        assert Path(result).parent.name == "csv"


def test_export_scored_papers_to_csv_creates_file(sample_scored_papers):
    """Test that scored papers CSV export creates a file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "ranked.csv"

        result = export_scored_papers_to_csv(sample_scored_papers, str(output_path))

        assert Path(result).exists()
        assert Path(result).suffix == ".csv"


def test_export_scored_papers_to_csv_contains_score_headers(sample_scored_papers):
    """Test that scored papers CSV contains score headers."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "ranked.csv"

        result = export_scored_papers_to_csv(sample_scored_papers, str(output_path))

        with open(result, "r", encoding="utf-8") as f:
            # Skip comment lines (P1-11 fix adds header comments)
            lines = f.readlines()
            data_lines = [line for line in lines if not line.startswith("#")]

        # Parse the data portion
        import io

        reader = csv.DictReader(io.StringIO("".join(data_lines)))
        headers = reader.fieldnames

        assert "rank" in headers
        assert "total_score" in headers
        assert "relevance_score" in headers
        assert "recency_score" in headers
        assert "citation_score" in headers


def test_export_scored_papers_to_csv_contains_scores(sample_scored_papers):
    """Test that scored papers CSV contains score values."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "ranked.csv"

        result = export_scored_papers_to_csv(sample_scored_papers, str(output_path))

        with open(result, "r", encoding="utf-8") as f:
            # Skip comment lines (P1-11 fix adds header comments)
            lines = f.readlines()
            data_lines = [line for line in lines if not line.startswith("#")]

        # Parse the data portion
        import io

        reader = csv.DictReader(io.StringIO("".join(data_lines)))
        rows = list(reader)

        assert len(rows) == 2
        assert rows[0]["rank"] == "1"
        assert rows[0]["total_score"] == "0.850"
        assert rows[0]["relevance_score"] == "0.900"
        assert rows[1]["rank"] == "2"


def test_export_papers_to_csv_handles_missing_year(sample_papers):
    """Test that CSV export handles missing year."""
    papers = [
        Paper(
            paper_id="paper1",
            title="Paper Without Year",
            abstract="Abstract",
            year=None,
            citations=10,
            url="https://example.com",
            source="arxiv",
        )
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "papers.csv"

        result = export_papers_to_csv(papers, str(output_path))

        with open(result, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        assert rows[0]["year"] == ""


def test_export_papers_to_csv_handles_missing_citations(sample_papers):
    """Test that CSV export handles missing citations."""
    papers = [
        Paper(
            paper_id="paper1",
            title="Paper Without Citations",
            abstract="Abstract",
            year=2023,
            citations=None,
            url="https://example.com",
            source="arxiv",
        )
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "papers.csv"

        result = export_papers_to_csv(papers, str(output_path))

        with open(result, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        assert rows[0]["citations"] == "0"
