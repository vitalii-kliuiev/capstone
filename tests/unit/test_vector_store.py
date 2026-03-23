"""
Unit tests for Vector Store
"""

import pytest
import os
import tempfile
import shutil
from typing import List

from tools.vector_store import (
    VectorStore,
    VectorStoreError,
    create_vector_store,
)


class TestVectorStore:
    """Tests for VectorStore class"""

    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing"""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        # Cleanup
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

    @pytest.fixture
    def vector_store(self, temp_dir):
        """Create vector store instance for testing"""
        return VectorStore(
            persist_directory=temp_dir,
            chunk_size=100,  # Smaller for testing
            chunk_overlap=20,
        )

    def test_init_creates_collection(self, temp_dir: str) -> None:
        """Test that initialization creates ChromaDB collection"""
        store = VectorStore(persist_directory=temp_dir)
        
        assert store.collection is not None
        assert store.collection.name == "equity_insight_kb"
        assert store.count() == 0

    def test_init_with_custom_parameters(self, temp_dir: str) -> None:
        """Test initialization with custom parameters"""
        store = VectorStore(
            persist_directory=temp_dir,
            chunk_size=500,
            chunk_overlap=50,
            collection_name="test_collection",
        )
        
        assert store.chunk_size == 500
        assert store.chunk_overlap == 50
        assert store.collection.name == "test_collection"

    def test_ingest_single_document(self, vector_store: VectorStore) -> None:
        """Test ingesting a single document"""
        documents = ["This is a test document about financial markets."]
        
        vector_store.ingest_documents(documents)
        
        # Should have at least one chunk
        assert vector_store.count() > 0

    def test_ingest_multiple_documents(self, vector_store: VectorStore) -> None:
        """Test ingesting multiple documents"""
        documents = [
            "Apple Inc. is a technology company.",
            "Microsoft Corporation develops software.",
            "Tesla Inc. manufactures electric vehicles.",
        ]
        
        vector_store.ingest_documents(documents)
        
        # Should have chunks from all documents
        assert vector_store.count() > 0

    def test_ingest_long_document_creates_multiple_chunks(self, vector_store: VectorStore) -> None:
        """Test that long documents are split into multiple chunks"""
        # Create a long document (longer than chunk_size=100)
        long_text = " ".join([f"Sentence {i} about financial markets." for i in range(20)])
        documents = [long_text]
        
        vector_store.ingest_documents(documents)
        
        # Should create multiple chunks
        assert vector_store.count() > 1

    def test_ingest_empty_documents_list(self, vector_store: VectorStore) -> None:
        """Test ingesting empty documents list"""
        vector_store.ingest_documents([])
        
        # Should remain empty
        assert vector_store.count() == 0

    def test_ingest_with_metadata(self, vector_store: VectorStore) -> None:
        """Test ingesting documents with metadata"""
        documents = ["Test document"]
        metadata = [{"source": "test", "category": "financial"}]
        
        vector_store.ingest_documents(documents, metadata=metadata)
        
        assert vector_store.count() > 0

    def test_query_returns_relevant_results(self, vector_store: VectorStore) -> None:
        """Test querying returns relevant results"""
        documents = [
            "Apple Inc. is a technology company that makes iPhones.",
            "Microsoft develops Windows operating system.",
            "Tesla manufactures electric vehicles and batteries.",
        ]
        
        vector_store.ingest_documents(documents)
        
        # Query for Apple-related content
        results = vector_store.query("Apple iPhone technology", top_k=2)
        
        assert len(results) > 0
        assert len(results) <= 2

    def test_query_empty_knowledge_base_returns_empty_list(self, vector_store: VectorStore) -> None:
        """Test querying empty knowledge base returns empty list"""
        results = vector_store.query("test query", top_k=5)
        
        assert results == []

    def test_query_empty_text_raises_error(self, vector_store: VectorStore) -> None:
        """Test that empty query text raises error"""
        with pytest.raises(VectorStoreError) as exc_info:
            vector_store.query("", top_k=5)
        
        assert "cannot be empty" in str(exc_info.value)

    def test_query_whitespace_text_raises_error(self, vector_store: VectorStore) -> None:
        """Test that whitespace-only query text raises error"""
        with pytest.raises(VectorStoreError) as exc_info:
            vector_store.query("   ", top_k=5)
        
        assert "cannot be empty" in str(exc_info.value)

    def test_query_respects_top_k_parameter(self, vector_store: VectorStore) -> None:
        """Test that query respects top_k parameter"""
        # Ingest multiple documents
        documents = [f"Document {i} about topic {i}" for i in range(10)]
        vector_store.ingest_documents(documents)
        
        # Query with top_k=3
        results = vector_store.query("topic", top_k=3)
        
        # Should return at most 3 results
        assert len(results) <= 3

    def test_query_top_k_larger_than_available(self, vector_store: VectorStore) -> None:
        """Test querying with top_k larger than available chunks"""
        documents = ["Single short document"]
        vector_store.ingest_documents(documents)
        
        # Request more results than available
        results = vector_store.query("document", top_k=100)
        
        # Should return all available results (not raise error)
        assert len(results) <= vector_store.count()

    def test_persist_does_not_raise_error(self, vector_store: VectorStore) -> None:
        """Test that persist method works without error"""
        documents = ["Test document"]
        vector_store.ingest_documents(documents)
        
        # Should not raise error
        vector_store.persist()

    def test_clear_removes_all_documents(self, vector_store: VectorStore) -> None:
        """Test that clear removes all documents"""
        documents = ["Document 1", "Document 2", "Document 3"]
        vector_store.ingest_documents(documents)
        
        assert vector_store.count() > 0
        
        vector_store.clear()
        
        assert vector_store.count() == 0

    def test_count_returns_correct_number(self, vector_store: VectorStore) -> None:
        """Test that count returns correct number of chunks"""
        assert vector_store.count() == 0
        
        documents = ["Short doc"]
        vector_store.ingest_documents(documents)
        
        count_after = vector_store.count()
        assert count_after > 0

    def test_persistence_across_instances(self, temp_dir: str) -> None:
        """Test that data persists across vector store instances"""
        # Create first instance and add data
        store1 = VectorStore(persist_directory=temp_dir)
        documents = ["Persistent document about markets"]
        store1.ingest_documents(documents)
        count1 = store1.count()
        
        # Create second instance with same directory
        store2 = VectorStore(persist_directory=temp_dir)
        count2 = store2.count()
        
        # Should have same count
        assert count2 == count1
        
        # Should be able to query the data
        results = store2.query("markets", top_k=5)
        assert len(results) > 0

    def test_document_chunking_consistency(self, temp_dir: str) -> None:
        """Test that same document produces consistent chunks"""
        document = "This is a test document. " * 20  # Long enough to create multiple chunks
        
        # Ingest same document twice in different stores
        store1 = VectorStore(persist_directory=temp_dir + "_1", chunk_size=100, chunk_overlap=20)
        store1.ingest_documents([document])
        count1 = store1.count()
        
        store2 = VectorStore(persist_directory=temp_dir + "_2", chunk_size=100, chunk_overlap=20)
        store2.ingest_documents([document])
        count2 = store2.count()
        
        # Should produce same number of chunks
        assert count1 == count2
        
        # Cleanup
        shutil.rmtree(temp_dir + "_1", ignore_errors=True)
        shutil.rmtree(temp_dir + "_2", ignore_errors=True)

    def test_query_semantic_similarity(self, vector_store: VectorStore) -> None:
        """Test that query returns semantically similar results"""
        documents = [
            "The stock market experienced significant gains today.",
            "Investors are optimistic about technology sector growth.",
            "Weather forecast predicts rain tomorrow.",
        ]
        
        vector_store.ingest_documents(documents)
        
        # Query about stock market
        results = vector_store.query("stock market performance", top_k=2)
        
        # Should return results (semantic search should find relevant content)
        assert len(results) > 0

    def test_multiple_queries_on_same_store(self, vector_store: VectorStore) -> None:
        """Test multiple queries on the same vector store"""
        documents = [
            "Apple releases new iPhone model.",
            "Microsoft announces cloud computing expansion.",
            "Tesla unveils new electric vehicle.",
        ]
        
        vector_store.ingest_documents(documents)
        
        # Multiple queries
        results1 = vector_store.query("Apple iPhone", top_k=1)
        results2 = vector_store.query("Microsoft cloud", top_k=1)
        results3 = vector_store.query("Tesla electric", top_k=1)
        
        # All queries should return results
        assert len(results1) > 0
        assert len(results2) > 0
        assert len(results3) > 0


class TestConvenienceFunction:
    """Tests for convenience function"""

    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing"""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        # Cleanup
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

    def test_create_vector_store_convenience_function(self, temp_dir: str) -> None:
        """Test convenience function creates vector store"""
        store = create_vector_store(persist_directory=temp_dir)
        
        assert isinstance(store, VectorStore)
        assert store.count() == 0

    def test_create_vector_store_with_custom_parameters(self, temp_dir: str) -> None:
        """Test convenience function with custom parameters"""
        store = create_vector_store(
            persist_directory=temp_dir,
            chunk_size=500,
            chunk_overlap=50,
        )
        
        assert store.chunk_size == 500
        assert store.chunk_overlap == 50
