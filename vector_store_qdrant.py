"""
Vector Store Module - Handles Qdrant operations (upsert/query)
Drop-in replacement for vector_store.py (Pinecone) with identical interface.
"""
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import os
import uuid
from types import SimpleNamespace
from dotenv import load_dotenv
from typing import List, Dict

load_dotenv()


class VectorStore:
    def __init__(self, index_name: str):
        """
        Initialize the Qdrant vector store.

        Args:
            index_name: Used as the Qdrant collection name (mirrors Pinecone's index_name)
        """
        self.index_name = index_name
        self.collection_name = index_name

        qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
        qdrant_api_key = os.getenv("QDRANT_API_KEY")
        self.dimension = int(os.getenv("EMBEDDING_DIMENSION", "1024"))

        if qdrant_api_key:
            self.client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        else:
            self.client = QdrantClient(url=qdrant_url)

        self._ensure_collection()
        print(f"✅ Qdrant vector store initialized with collection: {self.collection_name}")

    def _ensure_collection(self):
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.dimension, distance=Distance.COSINE),
            )
            print(f"✅ Created Qdrant collection: {self.collection_name}")

    def upsert_vectors(self, texts: List[str], embeddings: List[List[float]], metadata: List[Dict] = None) -> bool:
        """
        Insert or update vectors in Qdrant.

        Args:
            texts: List of text chunks
            embeddings: List of embeddings for each text
            metadata: Optional list of metadata dictionaries

        Returns:
            Boolean indicating success
        """
        if not texts or not embeddings:
            print("❌ Empty texts or embeddings provided")
            return False

        if len(texts) != len(embeddings):
            print("❌ Mismatch between texts and embeddings count")
            return False

        if metadata is None:
            metadata = [{}] * len(texts)

        points = []
        for i, (text, embedding) in enumerate(zip(texts, embeddings)):
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=embedding,
                    payload={"text": text, "chunk_index": i, **metadata[i]},
                )
            )

        try:
            self.client.upsert(collection_name=self.collection_name, points=points)
            print(f"✅ Upserted {len(points)} vectors to collection")
            return True
        except Exception as e:
            print(f"❌ Error upserting vectors: {e}")
            return False

    def query_vectors(self, query_embedding: List[float], top_k: int = 3, include_metadata: bool = True) -> List[Dict]:
        """
        Query vectors from Qdrant.

        Args:
            query_embedding: Embedding of the query text
            top_k: Number of results to return
            include_metadata: Whether to include payload in results

        Returns:
            List of matched vectors with scores and metadata
        """
        if not query_embedding:
            print("❌ Empty query embedding")
            return []

        try:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_embedding,
                limit=top_k,
                with_payload=include_metadata,
            )

            matches = []
            for point in response.points:
                payload = point.payload or {}
                matches.append(
                    {
                        "text": payload.get("text", ""),
                        "score": point.score,
                        "id": str(point.id),
                        "metadata": payload if include_metadata else {},
                    }
                )

            return matches

        except Exception as e:
            print(f"❌ Error querying vectors: {e}")
            return []

    def get_index_stats(self):
        """
        Get statistics about the Qdrant collection.

        Returns:
            Namespace with total_vector_count (compatible with Pinecone interface)
        """
        try:
            info = self.client.get_collection(self.collection_name)
            return SimpleNamespace(
                total_vector_count=info.points_count,
                collection_name=self.collection_name,
                status=str(info.status),
            )
        except Exception as e:
            print(f"❌ Error getting collection stats: {e}")
            return None

    def delete_all_vectors(self) -> bool:
        """
        Delete all vectors by dropping and recreating the collection.

        WARNING: This will delete all data!

        Returns:
            Boolean indicating success
        """
        try:
            self.client.delete_collection(self.collection_name)
            self._ensure_collection()
            print(f"✅ Deleted all vectors from collection")
            return True
        except Exception as e:
            print(f"❌ Error deleting vectors: {e}")
            return False
