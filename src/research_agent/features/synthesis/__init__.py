"""Research synthesis and gaps identification."""

from .gaps_finder import find_research_gaps, get_gaps_finder
from .generator import generate_synthesis, get_synthesis_generator

__all__ = [
    "generate_synthesis",
    "get_synthesis_generator",
    "find_research_gaps",
    "get_gaps_finder",
]
