"""Test embeddings encoder and vector store."""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from research_agent.embeddings import get_encoder, get_vector_store

logging.basicConfig(level=logging.INFO)


def main():
    """Test embeddings encoder and vector store."""
    print("=" * 60)
    print("Testing Embeddings Encoder")
    print("=" * 60)

    # Test encoder
    encoder = get_encoder()
    print(f"\nModel: {encoder.model_name}")
    print(f"Embedding dimension: {encoder.get_embedding_dimension()}")

    # Test single text encoding
    print("\nTesting single text encoding...")
    text = "Machine learning is a field of artificial intelligence."
    embedding = encoder.encode(text)
    print(f"Input: {text}")
    print(f"Embedding shape: {embedding.shape}")
    print(f"First 5 values: {embedding[:5]}")

    # Test batch encoding
    print("\nTesting batch encoding...")
    texts = [
        "Deep learning uses neural networks.",
        "Natural language processing analyzes text.",
        "Computer vision processes images.",
    ]
    embeddings = encoder.encode(texts)
    print(f"Encoded {len(texts)} texts")
    print(f"Embeddings shape: {embeddings.shape}")

    print("\n" + "=" * 60)
    print("Testing Chroma Vector Store")
    print("=" * 60)

    # Test vector store
    store = get_vector_store()
    print(f"\nVector store initialized")
    print(f"Current count: {store.count()}")

    # Add test papers
    print("\nAdding test papers...")
    paper_ids = ["test:1", "test:2", "test:3"]
    abstracts = [
        "This paper discusses machine learning algorithms for classification tasks.",
        "We present a novel approach to natural language understanding using transformers.",
        "Our research focuses on computer vision techniques for object detection.",
    ]
    metadatas = [
        {"title": "ML Classification", "year": 2024},
        {"title": "NLP with Transformers", "year": 2024},
        {"title": "Computer Vision", "year": 2024},
    ]

    store.add_papers(paper_ids, abstracts, metadatas)
    print(f"Papers added. New count: {store.count()}")

    # Test retrieval
    print("\nTesting embedding retrieval...")
    emb = store.get_embedding("test:1")
    if emb is not None:
        print(f"Retrieved embedding for test:1: shape={emb.shape}")
    else:
        print("ERROR: Could not retrieve embedding")

    # Test similarity search
    print("\nTesting similarity search...")
    query = "deep learning neural networks"
    print(f"Query: {query}")
    results = store.search_similar(query, n_results=2)
    print(f"Found {len(results['ids'][0])} similar papers:")
    for i, (paper_id, distance) in enumerate(
        zip(results["ids"][0], results["distances"][0]), 1
    ):
        print(f"  {i}. {paper_id} (distance: {distance:.4f})")

    # Clean up test data
    print("\nCleaning up test data...")
    store.delete_papers(paper_ids)
    print(f"Test papers deleted. Final count: {store.count()}")

    print("\n" + "=" * 60)
    print("All tests completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
