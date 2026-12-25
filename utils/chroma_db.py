import chromadb
import numpy as np

from utils.embedding_model import create_embeddings

# --------------------------------------------------
# ChromaDB Configuration
# --------------------------------------------------

client = chromadb.PersistentClient(path="vector_db")

# Keep the original collection and its 217 records untouched.
collection = client.get_or_create_collection(
    name="dataset_collection_v2",
    metadata={
        "description": (
            "Dataset-isolated RAG storage using SentenceTransformer embeddings"
        )
    },
    embedding_function=None,
)


# --------------------------------------------------
# Store Dataset Chunks
# --------------------------------------------------


def store_chunks(chunks, embeddings, dataset_id):
    """
    Store dataset chunks with their pre-generated embeddings.
    Each record is isolated using a dataset fingerprint.
    """

    if not chunks:
        return

    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueError("A valid dataset_id is required.")

    if embeddings is None:
        raise ValueError("Embeddings are required.")

    if isinstance(chunks, str):
        raise TypeError("Chunks must be a list of strings.")

    if not all(isinstance(chunk, str) and chunk.strip() for chunk in chunks):
        raise ValueError("Every chunk must be a non-empty string.")

    try:
        embedding_vectors = np.asarray(embeddings, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("Embeddings must contain valid numeric values.") from exc

    if embedding_vectors.ndim != 2:
        raise ValueError("Embeddings must be a two-dimensional array.")

    if len(chunks) != len(embedding_vectors):
        raise ValueError("The number of chunks and embeddings must match.")

    if embedding_vectors.shape[1] == 0:
        raise ValueError("Embedding vectors cannot be empty.")
    expected_dimension = create_embeddings(["dimension validation"]).shape[1]

    if embedding_vectors.shape[1] != expected_dimension:
        raise ValueError(
            f"Invalid embedding dimension. Expected "
            f"{expected_dimension}, got {embedding_vectors.shape[1]}."
        )

    if not np.isfinite(embedding_vectors).all():
        raise ValueError("Embeddings contain invalid numeric values.")

    ids = [f"{dataset_id}_{i}" for i in range(len(chunks))]

    metadatas = [
        {"dataset_id": dataset_id, "chunk_index": i} for i in range(len(chunks))
    ]

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embedding_vectors.tolist(),
        metadatas=metadatas,
    )


# --------------------------------------------------
# Search Dataset Chunks
# --------------------------------------------------


def search_chunks(query, dataset_id, n_results=3):
    """
    Search only within the specified dataset.
    Query embeddings use the same SentenceTransformer model.
    """

    if not isinstance(query, str):
        raise TypeError("Search query must be a string.")

    if not query.strip():
        return {}

    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueError("A valid dataset_id is required.")

    if isinstance(n_results, bool) or not isinstance(n_results, int):
        raise TypeError("n_results must be a positive integer.")

    if n_results <= 0:
        raise ValueError("n_results must be greater than zero.")

    query_embedding = np.asarray(create_embeddings([query]), dtype=np.float32)

    if query_embedding.ndim != 2 or query_embedding.shape[0] != 1:
        raise ValueError("Query embedding has an invalid shape.")

    if query_embedding.shape[1] == 0:
        raise ValueError("Query embedding cannot be empty.")

    if not np.isfinite(query_embedding).all():
        raise ValueError("Query embedding contains invalid values.")

    return collection.query(
        query_embeddings=query_embedding.tolist(),
        where={"dataset_id": dataset_id},
        n_results=n_results,
    )
