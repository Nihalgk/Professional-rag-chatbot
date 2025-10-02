"""
Tests for Generation Module

Test cases for LLM client and RAG pipeline functionality.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.generation.llm_client import LLMClient
from src.generation.rag_pipeline import RAGPipeline

class TestLLMClient:
    """Test cases for LLMClient class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        with patch('src.generation.llm_client.Perplexity') as mock_perplexity:
            mock_client = Mock()
            mock_perplexity.return_value = mock_client
            self.llm_client = LLMClient()
            self.mock_client = mock_client
    
    def test_init(self):
        """Test LLMClient initialization."""
        assert self.llm_client is not None
        assert self.llm_client.client is not None
        assert self.llm_client.model is not None
        assert self.llm_client.max_tokens > 0
        assert 0 <= self.llm_client.temperature <= 2
    
    def test_generate_response_success(self):
        """Test successful response generation."""
        # Mock Perplexity response
        mock_response = Mock()
        mock_response.text = "Test response"
        mock_response.prompt_tokens = 10
        mock_response.completion_tokens = 20
        mock_response.total_tokens = 30
        
        self.mock_client.complete.return_value = mock_response
        
        # Generate response
        messages = [{"role": "user", "content": "Test message"}]
        response = self.llm_client.generate_response(messages)
        
        assert response["content"] == "Test response"
        assert response["usage"]["total_tokens"] == 30
        assert response["finish_reason"] == "stop"
        assert self.mock_client.complete.called
    
    def test_generate_response_with_system_prompt(self):
        """Test response generation with system prompt."""
        mock_response = Mock()
        mock_response.text = "Test response"
        mock_response.prompt_tokens = 15
        mock_response.completion_tokens = 25
        mock_response.total_tokens = 40
        
        self.mock_client.complete.return_value = mock_response
        
        messages = [{"role": "user", "content": "Test message"}]
        system_prompt = "You are a helpful assistant."
        
        response = self.llm_client.generate_response(messages, system_prompt=system_prompt)
        
        # Check that system prompt is included in the call
        call_args = self.mock_client.complete.call_args
        called_prompt = call_args[0][0]  # First positional argument
        
        assert "System: You are a helpful assistant." in called_prompt
        assert "User: Test message" in called_prompt
        assert response["content"] == "Test response"
    
    def test_generate_response_error(self):
        """Test response generation with API error."""
        self.mock_client.chat.completions.create.side_effect = Exception("API Error")
        
        messages = [{"role": "user", "content": "Test message"}]
        response = self.llm_client.generate_response(messages)
        
        assert "error" in response
        assert "API Error" in response["error"]
        assert "apologize" in response["content"].lower()
    
    def test_generate_rag_response(self):
        """Test RAG-specific response generation."""
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Based on the context, the answer is..."
        mock_response.choices[0].finish_reason = "stop"
        mock_response.usage.prompt_tokens = 50
        mock_response.usage.completion_tokens = 30
        mock_response.usage.total_tokens = 80
        
        self.mock_client.chat.completions.create.return_value = mock_response
        
        query = "What is machine learning?"
        context = "Machine learning is a subset of artificial intelligence..."
        
        response = self.llm_client.generate_rag_response(query, context)
        
        assert response["content"] == "Based on the context, the answer is..."
        assert response["rag_context_length"] == len(context)
        assert response["query"] == query
    
    def test_summarize_text(self):
        """Test text summarization."""
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "This is a summary."
        mock_response.choices[0].finish_reason = "stop"
        mock_response.usage = Mock()
        
        self.mock_client.chat.completions.create.return_value = mock_response
        
        text = "This is a long text that needs to be summarized. " * 10
        summary = self.llm_client.summarize_text(text, max_length=50)
        
        assert summary == "This is a summary."
        assert self.mock_client.chat.completions.create.called
    
    def test_validate_api_key_success(self):
        """Test successful API key validation."""
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Hello"
        
        self.mock_client.chat.completions.create.return_value = mock_response
        
        result = self.llm_client.validate_api_key()
        assert result is True
    
    def test_validate_api_key_failure(self):
        """Test failed API key validation."""
        self.mock_client.chat.completions.create.side_effect = Exception("Invalid API key")
        
        result = self.llm_client.validate_api_key()
        assert result is False

class TestRAGPipeline:
    """Test cases for RAGPipeline class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        with patch('src.generation.rag_pipeline.DocumentRetriever') as mock_retriever_class, \
             patch('src.generation.rag_pipeline.LLMClient') as mock_llm_class:
            
            self.mock_retriever = Mock()
            self.mock_llm_client = Mock()
            
            mock_retriever_class.return_value = self.mock_retriever
            mock_llm_class.return_value = self.mock_llm_client
            
            self.rag_pipeline = RAGPipeline()
    
    def test_init(self):
        """Test RAGPipeline initialization."""
        assert self.rag_pipeline is not None
        assert self.rag_pipeline.retriever is not None
        assert self.rag_pipeline.llm_client is not None
        assert self.rag_pipeline.conversation_history == []
        assert self.rag_pipeline.is_initialized is False
    
    def test_initialize_success(self):
        """Test successful pipeline initialization."""
        self.mock_retriever.initialize.return_value = True
        self.mock_llm_client.validate_api_key.return_value = True
        
        result = self.rag_pipeline.initialize()
        
        assert result is True
        assert self.rag_pipeline.is_initialized is True
        assert self.mock_retriever.initialize.called
        assert self.mock_llm_client.validate_api_key.called
    
    def test_initialize_retriever_failure(self):
        """Test initialization with retriever failure."""
        self.mock_retriever.initialize.return_value = False
        
        result = self.rag_pipeline.initialize()
        
        assert result is False
        assert self.rag_pipeline.is_initialized is False
    
    def test_initialize_llm_failure(self):
        """Test initialization with LLM failure."""
        self.mock_retriever.initialize.return_value = True
        self.mock_llm_client.validate_api_key.return_value = False
        
        result = self.rag_pipeline.initialize()
        
        assert result is False
        assert self.rag_pipeline.is_initialized is False
    
    def test_process_query_not_initialized(self):
        """Test query processing when not initialized."""
        response = self.rag_pipeline.process_query("test query")
        
        assert "not initialized" in response["answer"].lower()
        assert "error" in response
    
    def test_process_query_empty_query(self):
        """Test query processing with empty query."""
        self.rag_pipeline.is_initialized = True
        
        response = self.rag_pipeline.process_query("")
        
        assert "valid question" in response["answer"].lower()
        assert response["query"] == ""
    
    def test_process_query_no_context(self):
        """Test query processing with no relevant context."""
        self.rag_pipeline.is_initialized = True
        self.mock_retriever.get_context_for_query.return_value = ""
        
        response = self.rag_pipeline.process_query("test query")
        
        assert "couldn't find" in response["answer"].lower()
        assert response["sources"] == []
        assert response["metadata"]["documents_found"] == 0
    
    def test_process_query_success(self):
        """Test successful query processing."""
        self.rag_pipeline.is_initialized = True
        
        # Mock retriever responses
        self.mock_retriever.get_context_for_query.return_value = "Relevant context"
        self.mock_retriever.get_sources_for_query.return_value = [
            {"filename": "test.txt", "similarity_score": 0.9}
        ]
        
        # Mock LLM response
        mock_llm_response = {
            "content": "Based on the context, the answer is...",
            "model": "gpt-3.5-turbo",
            "usage": {"total_tokens": 100}
        }
        self.mock_llm_client.generate_rag_response.return_value = mock_llm_response
        
        response = self.rag_pipeline.process_query("test query")
        
        assert response["answer"] == "Based on the context, the answer is..."
        assert len(response["sources"]) == 1
        assert response["metadata"]["documents_found"] == 1
        assert response["metadata"]["tokens_used"] == 100
    
    def test_clear_conversation_history(self):
        """Test conversation history clearing."""
        self.rag_pipeline.conversation_history = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"}
        ]
        
        self.rag_pipeline.clear_conversation_history()
        
        assert len(self.rag_pipeline.conversation_history) == 0
    
    def test_get_conversation_history(self):
        """Test getting conversation history."""
        test_history = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"}
        ]
        self.rag_pipeline.conversation_history = test_history
        
        history = self.rag_pipeline.get_conversation_history()
        
        assert history == test_history
        assert history is not self.rag_pipeline.conversation_history  # Should be a copy
    
    def test_get_system_status(self):
        """Test system status retrieval."""
        self.rag_pipeline.is_initialized = True
        self.rag_pipeline.conversation_history = [{"role": "user", "content": "test"}]
        self.mock_retriever.get_retrieval_stats.return_value = {"total_vectors": 100}
        
        status = self.rag_pipeline.get_system_status()
        
        assert status["initialized"] is True
        assert status["conversation_length"] == 1
        assert "retriever_stats" in status
        assert "settings" in status
    
    def test_batch_process_queries(self):
        """Test batch query processing."""
        self.rag_pipeline.is_initialized = True
        
        # Mock process_query to return simple responses
        def mock_process_query(query):
            return {"answer": f"Response to: {query}", "query": query}
        
        with patch.object(self.rag_pipeline, 'process_query', side_effect=mock_process_query):
            queries = ["Query 1", "Query 2", "Query 3"]
            responses = self.rag_pipeline.batch_process_queries(queries)
            
            assert len(responses) == 3
            assert all("answer" in response for response in responses)
            assert responses[0]["query"] == "Query 1"

class TestIntegration:
    """Integration tests for generation components."""
    
    @patch('src.generation.llm_client.Perplexity')
    @patch('src.generation.rag_pipeline.DocumentRetriever')
    def test_end_to_end_rag_pipeline(self, mock_retriever_class, mock_perplexity):
        """Test end-to-end RAG pipeline."""
        # Mock Perplexity client
        mock_client = Mock()
        mock_perplexity.return_value = mock_client
        
        # Mock successful API validation
        mock_response = Mock()
        mock_response.text = "Hello"
        mock_client.complete.return_value = mock_response
        
        # Mock retriever
        mock_retriever = Mock()
        mock_retriever.initialize.return_value = True
        mock_retriever.get_context_for_query.return_value = "Test context"
        mock_retriever.get_sources_for_query.return_value = []
        mock_retriever_class.return_value = mock_retriever
        
        # Create and initialize pipeline
        pipeline = RAGPipeline()
        success = pipeline.initialize()
        
        assert success is True
        
        # Mock RAG response
        rag_response = Mock()
        rag_response.text = "RAG response"
        rag_response.prompt_tokens = 10
        rag_response.completion_tokens = 20
        rag_response.total_tokens = 30
        mock_client.complete.return_value = rag_response
        
        # Process query
        response = pipeline.process_query("test query")
        
        assert "answer" in response
        assert response["query"] == "test query"

if __name__ == "__main__":
    pytest.main([__file__])