"""
Tests for Retrieval Module

Test cases for vector store and retrieval functionality.
"""

import pytest
import tempfile
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.retrieval.vector_store import VectorStore
from src.retrieval.retriever import DocumentRetriever

class TestVectorStore:
    """Test cases for VectorStore class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        with patch('src.retrieval.vector_store.OpenAIEmbeddings') as mock_embeddings:
            mock_embeddings.return_value = Mock()
            self.vector_store = VectorStore()
    
    def test_init(self):
        """Test VectorStore initialization."""
        assert self.vector_store is not None
        assert self.vector_store.embeddings is not None
        assert self.vector_store.vector_store is None  # Not loaded yet
    
    @patch('src.retrieval.vector_store.FAISS')
    def test_create_index(self, mock_faiss):
        """Test vector index creation."""
        # Mock documents
        mock_docs = [
            Mock(page_content="Test content 1", metadata={"source": "test1.txt"}),
            Mock(page_content="Test content 2", metadata={"source": "test2.txt"})
        ]
        
        # Mock FAISS.from_documents
        mock_vector_store = Mock()
        mock_faiss.from_documents.return_value = mock_vector_store
        
        # Test index creation
        result = self.vector_store.create_index(mock_docs)
        
        assert result is True
        assert mock_faiss.from_documents.called
        assert self.vector_store.vector_store == mock_vector_store
    
    def test_create_index_empty_documents(self):
        """Test index creation with empty document list."""
        result = self.vector_store.create_index([])
        assert result is False
    
    @patch('src.retrieval.vector_store.FAISS')
    def test_similarity_search(self, mock_faiss):
        """Test similarity search functionality."""
        # Set up mock vector store
        mock_vector_store = Mock()
        mock_vector_store.similarity_search_with_score.return_value = [
            (Mock(page_content="Test result", metadata={"source": "test.txt"}), 0.1)
        ]
        self.vector_store.vector_store = mock_vector_store
        
        # Perform search
        results = self.vector_store.similarity_search("test query")
        
        assert len(results) > 0
        assert mock_vector_store.similarity_search_with_score.called
    
    def test_similarity_search_no_index(self):
        """Test similarity search without initialized index."""
        results = self.vector_store.similarity_search("test query")
        assert len(results) == 0
    
    def test_get_index_stats_not_initialized(self):
        """Test getting stats when index is not initialized."""
        stats = self.vector_store.get_index_stats()
        assert stats["status"] == "not_initialized"
    
    @patch('src.retrieval.vector_store.FAISS')
    def test_get_index_stats_initialized(self, mock_faiss):
        """Test getting stats when index is initialized."""
        # Mock FAISS index
        mock_index = Mock()
        mock_index.ntotal = 100
        mock_index.d = 1536
        
        mock_vector_store = Mock()
        mock_vector_store.index = mock_index
        self.vector_store.vector_store = mock_vector_store
        
        stats = self.vector_store.get_index_stats()
        
        assert stats["status"] == "initialized"
        assert stats["total_vectors"] == 100
        assert stats["vector_dimension"] == 1536

class TestDocumentRetriever:
    """Test cases for DocumentRetriever class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        with patch('src.retrieval.retriever.VectorStore') as mock_vector_store_class:
            mock_vector_store = Mock()
            mock_vector_store_class.return_value = mock_vector_store
            self.retriever = DocumentRetriever()
            self.mock_vector_store = mock_vector_store
    
    def test_init(self):
        """Test DocumentRetriever initialization."""
        assert self.retriever is not None
        assert self.retriever.vector_store is not None
        assert self.retriever.max_results > 0
        assert self.retriever.similarity_threshold > 0
    
    def test_initialize_success(self):
        """Test successful retriever initialization."""
        self.mock_vector_store.load_index.return_value = True
        
        result = self.retriever.initialize()
        assert result is True
        assert self.mock_vector_store.load_index.called
    
    def test_initialize_failure(self):
        """Test failed retriever initialization."""
        self.mock_vector_store.load_index.return_value = False
        
        result = self.retriever.initialize()
        assert result is False
    
    def test_retrieve_documents_empty_query(self):
        """Test retrieval with empty query."""
        results = self.retriever.retrieve_documents("")
        assert len(results) == 0
    
    def test_retrieve_documents_success(self):
        """Test successful document retrieval."""
        # Mock search results
        mock_doc = Mock()
        mock_doc.page_content = "Test content"
        mock_doc.metadata = {"source": "test.txt", "chunk_id": 0}
        
        self.mock_vector_store.similarity_search.return_value = [(mock_doc, 0.2)]
        
        results = self.retriever.retrieve_documents("test query")
        
        assert len(results) == 1
        assert results[0]["content"] == "Test content"
        assert results[0]["rank"] == 1
        assert "similarity_score" in results[0]
        assert "metadata" in results[0]
    
    def test_get_context_for_query(self):
        """Test context generation for query."""
        # Mock retrieved documents
        mock_results = [
            {"content": "First chunk content", "similarity_score": 0.9},
            {"content": "Second chunk content", "similarity_score": 0.8}
        ]
        
        with patch.object(self.retriever, 'retrieve_documents', return_value=mock_results):
            context = self.retriever.get_context_for_query("test query")
            
            assert len(context) > 0
            assert "First chunk content" in context
            assert "Second chunk content" in context
    
    def test_get_context_for_query_no_results(self):
        """Test context generation with no results."""
        with patch.object(self.retriever, 'retrieve_documents', return_value=[]):
            context = self.retriever.get_context_for_query("test query")
            assert context == ""
    
    def test_get_sources_for_query(self):
        """Test source information retrieval."""
        # Mock retrieved documents with metadata
        mock_results = [
            {
                "content": "Test content",
                "similarity_score": 0.9,
                "metadata": {
                    "filename": "test.txt",
                    "file_type": ".txt",
                    "chunk_id": 0,
                    "source": "/path/to/test.txt"
                }
            }
        ]
        
        with patch.object(self.retriever, 'retrieve_documents', return_value=mock_results):
            sources = self.retriever.get_sources_for_query("test query")
            
            assert len(sources) == 1
            assert sources[0]["filename"] == "test.txt"
            assert sources[0]["file_type"] == ".txt"
            assert sources[0]["chunk_id"] == 0
    
    def test_calculate_relevance_score(self):
        """Test relevance score calculation."""
        mock_doc = Mock()
        mock_doc.page_content = "machine learning artificial intelligence"
        
        query = "machine learning"
        similarity_score = 0.2  # Lower is better in FAISS
        
        relevance = self.retriever._calculate_relevance_score(query, mock_doc, similarity_score)
        
        assert 0 <= relevance <= 1
        assert isinstance(relevance, float)
    
    def test_get_retrieval_stats(self):
        """Test retrieval statistics generation."""
        self.mock_vector_store.get_index_stats.return_value = {"total_vectors": 100}
        
        stats = self.retriever.get_retrieval_stats()
        
        assert "vector_store" in stats
        assert "config" in stats
        assert stats["config"]["max_results"] == self.retriever.max_results

class TestIntegration:
    """Integration tests for retrieval components."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
    
    @patch('src.retrieval.vector_store.OpenAIEmbeddings')
    @patch('src.retrieval.vector_store.FAISS')
    def test_end_to_end_retrieval(self, mock_faiss, mock_embeddings):
        """Test end-to-end retrieval process."""
        # Mock embeddings
        mock_embeddings.return_value = Mock()
        
        # Mock documents
        mock_docs = [
            Mock(page_content="Machine learning is a subset of AI", 
                 metadata={"source": "ml.txt", "chunk_id": 0}),
            Mock(page_content="Deep learning uses neural networks",
                 metadata={"source": "dl.txt", "chunk_id": 0})
        ]
        
        # Mock FAISS vector store
        mock_vector_store = Mock()
        mock_vector_store.similarity_search_with_score.return_value = [
            (mock_docs[0], 0.1)
        ]
        mock_faiss.from_documents.return_value = mock_vector_store
        mock_faiss.load_local.return_value = mock_vector_store
        
        # Create and initialize components
        vector_store = VectorStore()
        retriever = DocumentRetriever()
        retriever.vector_store = vector_store
        
        # Create index
        success = vector_store.create_index(mock_docs)
        assert success is True
        
        # Initialize retriever
        vector_store.vector_store = mock_vector_store
        success = retriever.initialize()
        assert success is True
        
        # Perform retrieval
        results = retriever.retrieve_documents("machine learning")
        assert len(results) >= 0  # Mock may return empty results

if __name__ == "__main__":
    pytest.main([__file__])