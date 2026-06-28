"""
Retriever Module - Handles retrieval logic for RAG
LangSmith tracing is applied to each step (embedding → vector search → retrieve).
"""
from dotenv import load_dotenv
load_dotenv()  # must run before langsmith reads env vars (its get_env_var is lru_cached)

from typing import List, Dict, Optional
from langsmith import traceable, get_current_run_tree


class Retriever:
    def __init__(self, vector_store, embeddings_module):
        """
        Initialize the retriever.

        Args:
            vector_store: Instance of VectorStore class (Pinecone or Qdrant)
            embeddings_module: Instance of EmbeddingsModule class
        """
        self.vector_store = vector_store
        self.embeddings_module = embeddings_module
        # Detect backend for tagging LangSmith traces
        vs_module = type(vector_store).__module__
        self._backend = "qdrant" if "qdrant" in vs_module else "pinecone"
        print("✅ Retriever initialized")

    @traceable(run_type="embedding", name="embed_query")
    def _embed_query(self, query: str) -> Optional[List[float]]:
        """Embed the query text — traced as a child embedding span."""
        return self.embeddings_module.generate_embedding(query)

    @traceable(run_type="retriever", name="vector_store_search")
    def _vector_store_search(
        self, query_embedding: List[float], top_k: int, backend: str
    ) -> List[Dict]:
        """
        Run similarity search against the vector store.
        `backend` is surfaced as an input in LangSmith so traces are filterable
        by vector DB without any extra config.
        """
        return self.vector_store.query_vectors(
            query_embedding=query_embedding,
            top_k=top_k,
            include_metadata=True,
        )

    @traceable(run_type="retriever", name="retrieve")
    def retrieve(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        Retrieve relevant chunks for a query.
        Traced as a parent span with two child spans:
          1. embed_query  (embedding)
          2. vector_store_search  (retriever) — tagged with backend name

        Args:
            query: Query text
            top_k: Number of results to return

        Returns:
            List of retrieved chunks with scores
        """
        # Attach backend to the parent run so it's visible in the LangSmith UI
        rt = get_current_run_tree()
        if rt is not None:
            rt.add_metadata({"vector_backend": self._backend})
            rt.add_tags([self._backend])

        try:
            query_embedding = self._embed_query(query)

            if not query_embedding:
                print("❌ Failed to generate query embedding")
                return []

            results = self._vector_store_search(query_embedding, top_k, backend=self._backend)
            return results

        except Exception as e:
            print(f"❌ Error in retrieval: {e}")
            return []

    @traceable(run_type="retriever", name="retrieve_with_threshold")
    def retrieve_with_score_threshold(
        self, query: str, top_k: int = 3, min_score: float = 0.0
    ) -> List[Dict]:
        """
        Retrieve relevant chunks with a minimum score threshold.

        Args:
            query: Query text
            top_k: Number of results to return
            min_score: Minimum similarity score threshold

        Returns:
            List of retrieved chunks above the score threshold
        """
        results = self.retrieve(query, top_k)
        return [r for r in results if r.get("score", 0) >= min_score]

    def get_retrieval_info(self, query: str, top_k: int = 3) -> Dict:
        """
        Get detailed retrieval information including scores.

        Args:
            query: Query text
            top_k: Number of results to return

        Returns:
            Dictionary with retrieval info
        """
        results = self.retrieve(query, top_k)
        return {
            "query": query,
            "num_results": len(results),
            "results": results,
            "max_score": max((r["score"] for r in results), default=0),
            "min_score": min((r["score"] for r in results), default=0),
            "avg_score": sum(r["score"] for r in results) / len(results) if results else 0,
        }
