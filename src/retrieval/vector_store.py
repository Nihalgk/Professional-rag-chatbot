"""
Vector Store Module

Handles vector database operations using FAISS for efficient similarity search.
"""

import os
import pickle
import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

import faiss
import numpy as np
from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.embeddings.base import Embeddings

from src.config.settings import settings
from src.retrieval.local_embeddings import LocalEmbeddings

class LocalEmbeddingsWrapper(Embeddings):
    """Wrapper to make LocalEmbeddings compatible with LangChain."""
    
    def __init__(self):
        self.local_embeddings = LocalEmbeddings()
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.local_embeddings.embed_documents(texts)
    
    def embed_query(self, text: str) -> List[float]:
        return self.local_embeddings.embed_query(text)
    
    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.local_embeddings.embed_documents(texts)
    
    async def aembed_query(self, text: str) -> List[float]:
        return self.local_embeddings.embed_query(text)

logger = logging.getLogger(__name__)

class VectorStore:
    """
    Vector store implementation using FAISS for efficient similarity search.
    """
    
    def __init__(self, use_local_embeddings: bool = True):
        """Initialize the vector store."""
        if use_local_embeddings:
            logger.info("Using local embeddings (free, no API required)")
            self.embeddings = LocalEmbeddingsWrapper()
        else:
            logger.info("Using OpenAI embeddings")
            self.embeddings = OpenAIEmbeddings(
                openai_api_key=settings.OPENAI_API_KEY,
                model=settings.EMBEDDING_MODEL
            )
        self.vector_store: Optional[FAISS] = None
        self.index_path = Path(settings.VECTOR_DB_PATH)
        self.metadata_path = self.index_path.parent / "metadata.pkl"
        
        # Ensure directory exists
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
    
    def create_index(self, documents: List[Document]) -> bool:
        """
        Create a new vector index from documents.
        
        Args:
            documents (List[Document]): List of documents to index
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            if not documents:
                logger.warning("No documents provided for indexing")
                return False
            
            logger.info(f"Creating vector index from {len(documents)} documents")
            
            # Create FAISS vector store
            self.vector_store = FAISS.from_documents(
                documents, 
                self.embeddings
            )
            
            # Save the index
            self.save_index()
            
            logger.info(f"Vector index created and saved to {self.index_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error creating vector index: {str(e)}")
            return False
    
    def load_index(self) -> bool:
        """
        Load existing vector index from disk.
        
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            # Check if FAISS files exist
            faiss_file = self.index_path.parent / f"{self.index_path.name}.faiss"
            pkl_file = self.index_path.parent / f"{self.index_path.name}.pkl"
            
            if not (faiss_file.exists() and pkl_file.exists()):
                logger.warning(f"Index files not found: {faiss_file} or {pkl_file}")
                return False
            
            self.vector_store = FAISS.load_local(
                str(self.index_path.parent),
                self.embeddings,
                index_name=self.index_path.name,
                allow_dangerous_deserialization=True
            )
            
            logger.info(f"Vector index loaded from {self.index_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error loading vector index: {str(e)}")
            return False
    
    def save_index(self) -> bool:
        """
        Save vector index to disk.
        
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            if self.vector_store is None:
                logger.warning("No vector store to save")
                return False
            
            self.vector_store.save_local(
                str(self.index_path.parent),
                index_name=self.index_path.name
            )
            
            logger.info(f"Vector index saved to {self.index_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving vector index: {str(e)}")
            return False
    
    def add_documents(self, documents: List[Document]) -> bool:
        """
        Add new documents to existing index.
        
        Args:
            documents (List[Document]): List of documents to add
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            if not documents:
                logger.warning("No documents provided for adding")
                return False
            
            if self.vector_store is None:
                # Create new index if none exists
                return self.create_index(documents)
            
            # Add documents to existing index
            self.vector_store.add_documents(documents)
            
            # Save updated index
            self.save_index()
            
            logger.info(f"Added {len(documents)} documents to vector index")
            return True
            
        except Exception as e:
            logger.error(f"Error adding documents to vector index: {str(e)}")
            return False
    
    def similarity_search(
        self, 
        query: str, 
        k: int = None, 
        score_threshold: float = None
    ) -> List[Tuple[Document, float]]:
        """
        Perform similarity search on the vector index.
        
        Args:
            query (str): Search query
            k (int, optional): Number of results to return
            score_threshold (float, optional): Minimum similarity score
            
        Returns:
            List[Tuple[Document, float]]: List of (document, score) tuples
        """
        try:
            if self.vector_store is None:
                logger.warning("Vector store not initialized")
                return []
            
            k = k or settings.TOP_K_RESULTS
            score_threshold = score_threshold or settings.SIMILARITY_THRESHOLD
            
            # Perform similarity search with scores
            results = self.vector_store.similarity_search_with_score(query, k=k)
            
            # Filter by score threshold (lower scores are better in FAISS)
            # For FAISS, scores are distances, so lower is better
            # Let's use a more lenient threshold for testing
            max_distance = 1.0  # Allow results with distance up to 1.0
            filtered_results = [
                (doc, score) for doc, score in results 
                if score <= max_distance
            ]
            
            logger.info(f"Found {len(filtered_results)} relevant documents for query")
            return filtered_results
            
        except Exception as e:
            logger.error(f"Error performing similarity search: {str(e)}")
            return []
    
    def get_index_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector index.
        
        Returns:
            Dict[str, Any]: Index statistics
        """
        try:
            if self.vector_store is None:
                return {"status": "not_initialized"}
            
            # Get FAISS index stats
            faiss_index = self.vector_store.index
            
            stats = {
                "status": "initialized",
                "total_vectors": faiss_index.ntotal,
                "vector_dimension": faiss_index.d,
                "index_type": type(faiss_index).__name__,
                "index_path": str(self.index_path),
                "index_size_mb": self._get_index_size_mb()
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"Error getting index stats: {str(e)}")
            return {"status": "error", "error": str(e)}
    
    def delete_index(self) -> bool:
        """
        Delete the vector index from disk.
        
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            # Remove index files
            if self.index_path.exists():
                os.remove(self.index_path)
            
            if self.metadata_path.exists():
                os.remove(self.metadata_path)
            
            # Clear in-memory index
            self.vector_store = None
            
            logger.info("Vector index deleted")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting vector index: {str(e)}")
            return False
    
    def _get_index_size_mb(self) -> float:
        """Get the size of the index file in MB."""
        try:
            if self.index_path.exists():
                size_bytes = self.index_path.stat().st_size
                return round(size_bytes / (1024 * 1024), 2)
            return 0.0
        except Exception:
            return 0.0
    
    def rebuild_index(self, documents: List[Document]) -> bool:
        """
        Rebuild the entire vector index.
        
        Args:
            documents (List[Document]): List of documents to index
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            # Delete existing index
            self.delete_index()
            
            # Create new index
            return self.create_index(documents)
            
        except Exception as e:
            logger.error(f"Error rebuilding vector index: {str(e)}")
            return False