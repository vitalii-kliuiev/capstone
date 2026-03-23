"""
Vector Store Tool for EquityInsight

This module provides RAG (Retrieval-Augmented Generation) capabilities using ChromaDB
with sentence-transformers for embeddings. Implements CrewAI BaseTool for integration
with the agent system.
"""

import os

# Disable ChromaDB telemetry BEFORE importing chromadb to prevent PostHog errors
os.environ["ANONYMIZED_TELEMETRY"] = "False"

from typing import List, Optional, Type

from pydantic import BaseModel, Field

try:
    import chromadb
    from chromadb.config import Settings
    from chromadb.utils import embedding_functions
except ImportError:
    chromadb = None  # type: ignore
    Settings = None  # type: ignore
    embedding_functions = None  # type: ignore

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    RecursiveCharacterTextSplitter = None  # type: ignore

try:
    from crewai_tools import BaseTool
except ImportError:
    BaseTool = object  # type: ignore


class VectorStoreInput(BaseModel):
    """Input schema for Vector Store tool"""

    query_text: str = Field(description="Query text for semantic search")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of results to return")


class VectorStoreError(Exception):
    """Custom exception for Vector Store errors"""

    pass


class VectorStore:
    """
    Vector Store for RAG-based knowledge retrieval.
    
    This class provides:
    - Document ingestion with recursive character splitting
    - Semantic search using sentence-transformers embeddings
    - Persistent storage with ChromaDB
    - Empty knowledge base handling
    """

    def __init__(
        self,
        persist_directory: str = "./chroma_db",
        embedding_model: str = "sentence-transformers/all-mpnet-base-v2",
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        collection_name: str = "equity_insight_kb",
    ) -> None:
        """
        Initialize Vector Store.
        
        Args:
            persist_directory: Directory for ChromaDB persistence
            embedding_model: Sentence transformer model name
            chunk_size: Size of text chunks for splitting
            chunk_overlap: Overlap between chunks
            collection_name: Name of the ChromaDB collection
        """
        if chromadb is None:
            raise VectorStoreError(
                "ChromaDB not installed. Install with: pip install chromadb"
            )
        
        if RecursiveCharacterTextSplitter is None:
            raise VectorStoreError(
                "langchain-text-splitters not installed. "
                "Install with: pip install langchain-text-splitters"
            )
        
        self.persist_directory = persist_directory
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.collection_name = collection_name
        
        # Initialize ChromaDB client with telemetry disabled
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )
        
        # Initialize embedding function
        self.embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=embedding_model
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_function,
        )
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            is_separator_regex=False,
        )

    def ingest_documents(self, documents: List[str], metadata: Optional[List[dict]] = None) -> None:
        """
        Ingest documents into the vector store.
        
        Documents are split into chunks using recursive character splitting,
        then embedded and stored in ChromaDB.
        
        Args:
            documents: List of document texts to ingest
            metadata: Optional list of metadata dicts (one per document)
            
        Raises:
            VectorStoreError: If ingestion fails
        """
        if not documents:
            return
        
        try:
            all_chunks = []
            all_metadata = []
            all_ids = []
            
            for doc_idx, document in enumerate(documents):
                # Split document into chunks
                chunks = self.text_splitter.split_text(document)
                
                # Create metadata for each chunk
                for chunk_idx, chunk in enumerate(chunks):
                    all_chunks.append(chunk)
                    
                    # Create chunk metadata
                    chunk_metadata = {
                        "doc_idx": doc_idx,
                        "chunk_idx": chunk_idx,
                        "source": f"doc_{doc_idx}",
                    }
                    
                    # Add user-provided metadata if available
                    if metadata and doc_idx < len(metadata):
                        chunk_metadata.update(metadata[doc_idx])
                    
                    all_metadata.append(chunk_metadata)
                    
                    # Create unique ID for chunk
                    chunk_id = f"doc_{doc_idx}_chunk_{chunk_idx}"
                    all_ids.append(chunk_id)
            
            # Add chunks to collection
            if all_chunks:
                self.collection.add(
                    documents=all_chunks,
                    metadatas=all_metadata,
                    ids=all_ids,
                )
        
        except Exception as e:
            raise VectorStoreError(f"Failed to ingest documents: {str(e)}") from e

    def query(self, query_text: str, top_k: int = 5) -> List[str]:
        """
        Query the vector store for relevant chunks.
        
        Args:
            query_text: Query text for semantic search
            top_k: Number of results to return
            
        Returns:
            List of relevant text chunks
            
        Raises:
            VectorStoreError: If query fails
        """
        if not query_text or not query_text.strip():
            raise VectorStoreError("Query text cannot be empty")
        
        try:
            # Check if collection is empty
            count = self.collection.count()
            if count == 0:
                # Return empty list for empty knowledge base
                return []
            
            # Query the collection
            results = self.collection.query(
                query_texts=[query_text],
                n_results=min(top_k, count),  # Don't request more than available
            )
            
            # Extract documents from results
            documents = results.get("documents", [[]])[0]
            
            return documents
        
        except Exception as e:
            raise VectorStoreError(f"Failed to query vector store: {str(e)}") from e

    def persist(self) -> None:
        """
        Persist the vector store to disk.
        
        Note: ChromaDB PersistentClient automatically persists changes,
        so this method is mainly for explicit persistence confirmation.
        """
        # ChromaDB PersistentClient automatically persists
        # This method is here for API compatibility
        pass

    def clear(self) -> None:
        """
        Clear all documents from the collection.
        
        Useful for testing and resetting the knowledge base.
        """
        try:
            # Delete the collection
            self.client.delete_collection(name=self.collection_name)
            
            # Recreate empty collection
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=self.embedding_function,
            )
        except Exception as e:
            raise VectorStoreError(f"Failed to clear collection: {str(e)}") from e

    def count(self) -> int:
        """
        Get the number of chunks in the collection.
        
        Returns:
            Number of chunks stored
        """
        return self.collection.count()


class VectorStoreTool(BaseTool):
    """
    CrewAI Tool wrapper for Vector Store.
    
    This tool can be used by CrewAI agents to query the knowledge base.
    """

    name: str = "Vector Store"
    description: str = (
        "Performs semantic search in the knowledge base to retrieve relevant information. "
        "Use this tool to find context and background information about companies, "
        "financial concepts, or market conditions. Returns the most relevant text chunks "
        "based on semantic similarity to your query."
    )
    args_schema: Type[BaseModel] = VectorStoreInput

    def __init__(
        self,
        persist_directory: str = "./chroma_db",
        embedding_model: str = "sentence-transformers/all-mpnet-base-v2",
        chunk_size: int = 800,
        chunk_overlap: int = 100,
    ) -> None:
        """Initialize Vector Store Tool"""
        super().__init__()
        self.store = VectorStore(
            persist_directory=persist_directory,
            embedding_model=embedding_model,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def _run(self, query_text: str, top_k: int = 5) -> str:
        """
        Execute the Vector Store tool.
        
        Args:
            query_text: Query text for semantic search
            top_k: Number of results to return
            
        Returns:
            str: Formatted results or error message
        """
        try:
            results = self.store.query(query_text, top_k)
            
            if not results:
                return "No relevant information found in knowledge base."
            
            # Format results
            formatted = f"Found {len(results)} relevant chunks:\n\n"
            for idx, chunk in enumerate(results, 1):
                formatted += f"[{idx}] {chunk}\n\n"
            
            return formatted.strip()
        
        except VectorStoreError as e:
            return f"Error: {str(e)}"
        except Exception as e:
            return f"Unexpected error: {str(e)}"


# Convenience functions for direct usage
def create_vector_store(
    persist_directory: str = "./chroma_db",
    embedding_model: str = "sentence-transformers/all-mpnet-base-v2",
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> VectorStore:
    """
    Convenience function to create a vector store.
    
    Args:
        persist_directory: Directory for ChromaDB persistence
        embedding_model: Sentence transformer model name
        chunk_size: Size of text chunks
        chunk_overlap: Overlap between chunks
        
    Returns:
        VectorStore: Initialized vector store
    """
    return VectorStore(
        persist_directory=persist_directory,
        embedding_model=embedding_model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
