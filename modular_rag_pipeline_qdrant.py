"""
Modular RAG Pipeline (Qdrant) - Same interface as modular_rag_pipeline.py
Swap in Qdrant as the vector backend; everything else is unchanged.
"""
from embeddings_module import EmbeddingsModule
from document_preprocessor import DocumentPreprocessor
from vector_store_qdrant import VectorStore

from retriever import Retriever
from response_generator import ResponseGenerator
from typing import List, Dict
import os


class ModularRAGPipeline:
    def __init__(self, index_name: str = None):
        """
        Initialize the modular RAG pipeline with Qdrant as the vector store.

        Args:
            index_name: Qdrant collection name (falls back to QDRANT_COLLECTION_NAME env var)
        """
        if index_name is None:
            index_name = os.getenv("QDRANT_COLLECTION_NAME", "rag-collection")

        print("\n" + "=" * 60)
        print("🚀 Initializing Modular RAG Pipeline (Qdrant)")
        print("=" * 60)

        self.embeddings_module = EmbeddingsModule()
        self.preprocessor = DocumentPreprocessor()
        self.vector_store = VectorStore(index_name)
        self.retriever = Retriever(self.vector_store, self.embeddings_module)
        self.response_generator = ResponseGenerator()

        print("=" * 60)
        print("✅ Modular RAG Pipeline (Qdrant) Ready!")
        print("=" * 60 + "\n")

    def ingest_documents(self, file_path: str = "sample.txt") -> bool:
        """
        Ingest documents into Qdrant.

        Args:
            file_path: Path to the document file

        Returns:
            Boolean indicating success
        """
        print(f"\n📄 Ingesting documents from: {file_path}")
        print("-" * 60)

        chunks = self.preprocessor.process_from_file(file_path)

        if not chunks:
            print("❌ No chunks created from document")
            return False

        print(f"✅ Created {len(chunks)} chunks")

        print("\n🔗 Generating embeddings...")
        embeddings = self.embeddings_module.generate_embeddings_batch(chunks)

        if not embeddings:
            print("❌ Failed to generate embeddings")
            return False

        print(f"✅ Generated {len(embeddings)} embeddings")

        print("\n\n💾 Storing vectors in Qdrant...")
        success = self.vector_store.upsert_vectors(chunks, embeddings)

        if success:
            print("✅ Document ingestion complete!")
            stats = self.vector_store.get_index_stats()
            if stats:
                print(f"📊 Collection stats: {stats.total_vector_count} total vectors")
        else:
            print("❌ Failed to store vectors")

        return success

    def query(self, question: str, top_k: int = 3) -> Dict:
        """
        Query the RAG system.

        Args:
            question: User's question
            top_k: Number of relevant chunks to retrieve

        Returns:
            Dictionary with answer and metadata
        """
        print(f"\n🔍 Processing Query: {question}")
        print("-" * 60)

        print("📚 Retrieving relevant context...")
        retrieved_chunks = self.retriever.retrieve(question, top_k)

        if not retrieved_chunks:
            print("⚠️ No relevant context found")
            return {
                "answer": "No relevant information found in the knowledge base.",
                "query": question,
                "sources": [],
                "scores": [],
            }

        print(f"✅ Found {len(retrieved_chunks)} relevant chunks")

        if retrieved_chunks:
            print("\n📊 Relevance Scores:")
            for i, chunk in enumerate(retrieved_chunks, 1):
                score = chunk.get("score", 0)
                preview = chunk.get("text", "")[:50] + "..."
                print(f"  {i}. Score: {score:.4f} - {preview}")

        print("\n💬 Generating answer...")
        result = self.response_generator.generate_response_with_scores(question, retrieved_chunks)

        print("\n✅ Query processed successfully!")
        print("=" * 60)

        return result

    def chat(self, question: str, top_k: int = 3):
        """
        Chat interface for the RAG system.

        Args:
            question: User's question
            top_k: Number of relevant chunks to retrieve

        Returns:
            Dictionary with answer
        """
        result = self.query(question, top_k)

        print(f"\n❓ Question: {result.get('query', question)}")
        print(f"💡 Answer: {result.get('response', result.get('answer', ''))}")
        print(f"📊 Relevance: {result.get('avg_score', 0):.4f} (avg)")
        print("=" * 60)

        return result

    def get_pipeline_info(self) -> Dict:
        """
        Get information about the pipeline components.

        Returns:
            Dictionary with pipeline information
        """
        return {
            "embeddings_model": self.embeddings_module.model_name,
            "chunk_size": self.preprocessor.chunk_size,
            "chunk_overlap": self.preprocessor.chunk_overlap,
            "index_name": self.vector_store.index_name,
            "llm_model": self.response_generator.model_name,
            "temperature": self.response_generator.temperature,
            "vector_backend": "qdrant",
        }


if __name__ == "__main__":
    rag = ModularRAGPipeline()

    print("\n📚 Starting document ingestion...")
    rag.ingest_documents("knowledgebase/support_catalogue.csv")

    print("\n\n" + "=" * 60)
    print("🤖 Starting RAG Queries")
    print("=" * 60)

    queries = ["How do I return a product?"]

    for query in queries:
        rag.chat(query)
        print("\n")
