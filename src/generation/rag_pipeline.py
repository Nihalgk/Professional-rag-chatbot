"""
RAG Pipeline Module

Orchestrates the complete Retrieval-Augmented Generation pipeline.
"""

import logging
from typing import Dict, Any, List, Optional, Tuple
import time

from src.retrieval.retriever import DocumentRetriever
from src.generation.llm_client import LLMClient
from src.config.settings import settings

logger = logging.getLogger(__name__)

class RAGPipeline:
    """
    Complete RAG pipeline that combines document retrieval with response generation.
    """
    
    def __init__(self, use_local_embeddings: bool = True):
        """Initialize the RAG pipeline."""
        self.retriever = DocumentRetriever(use_local_embeddings=use_local_embeddings)
        self.llm_client = LLMClient()
        self.conversation_history: List[Dict[str, str]] = []
        self.is_initialized = False
        
        logger.info("RAG pipeline created")
    
    def initialize(self) -> bool:
        """
        Initialize the RAG pipeline components.
        
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            logger.info("Initializing RAG pipeline...")
            
            # Initialize retriever
            if not self.retriever.initialize():
                logger.error("Failed to initialize document retriever")
                return False
            
            # Validate LLM client (non-blocking)
            if not self.llm_client.validate_api_key():
                logger.warning("LLM API key validation failed - will validate during first use")
                # Don't fail initialization, just log the warning
            
            self.is_initialized = True
            logger.info("RAG pipeline initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error initializing RAG pipeline: {str(e)}")
            return False
    
    def process_query(
        self,
        query: str,
        include_sources: bool = True,
        max_context_length: int = 4000,
        temperature: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Process a user query through the complete RAG pipeline.
        
        Args:
            query (str): User query
            include_sources (bool): Whether to include source information
            max_context_length (int): Maximum context length for retrieval
            temperature (float, optional): LLM temperature parameter
            
        Returns:
            Dict[str, Any]: Complete response with answer, sources, and metadata
        """
        start_time = time.time()
        
        try:
            if not self.is_initialized:
                return {
                    "answer": "System not initialized. Please contact support.",
                    "error": "RAG pipeline not initialized",
                    "query": query
                }
            
            if not query.strip():
                return {
                    "answer": "Please provide a valid question.",
                    "error": "Empty query",
                    "query": query
                }
            
            logger.info(f"Processing query: '{query[:100]}...'")
            
            # Step 1: Retrieve relevant documents
            retrieval_start = time.time()
            context = self.retriever.get_context_for_query(
                query=query,
                max_context_length=max_context_length
            )
            retrieval_time = time.time() - retrieval_start
            
            if not context:
                return {
                    "answer": "I couldn't find any relevant information in the knowledge base to answer your question. Please try rephrasing your question or ask about a different topic.",
                    "sources": [],
                    "query": query,
                    "metadata": {
                        "retrieval_time": retrieval_time,
                        "generation_time": 0,
                        "total_time": time.time() - start_time,
                        "context_length": 0,
                        "documents_found": 0
                    }
                }
            
            # Step 2: Generate response using LLM
            generation_start = time.time()
            llm_response = self.llm_client.generate_rag_response(
                query=query,
                context=context,
                conversation_history=self.conversation_history[-6:] if self.conversation_history else None
            )
            generation_time = time.time() - generation_start
            
            # Step 3: Get source information (if requested)
            sources = []
            if include_sources:
                sources = self.retriever.get_sources_for_query(query)
            
            # Step 4: Update conversation history
            self.conversation_history.append({
                "role": "user",
                "content": query
            })
            self.conversation_history.append({
                "role": "assistant", 
                "content": llm_response.get("content", "")
            })
            
            # Keep conversation history manageable
            if len(self.conversation_history) > 20:
                self.conversation_history = self.conversation_history[-20:]
            
            # Step 5: Prepare final response
            total_time = time.time() - start_time
            
            response = {
                "answer": llm_response.get("content", "I apologize, but I couldn't generate a proper response."),
                "sources": sources,
                "query": query,
                "metadata": {
                    "retrieval_time": round(retrieval_time, 3),
                    "generation_time": round(generation_time, 3),
                    "total_time": round(total_time, 3),
                    "context_length": len(context),
                    "documents_found": len(sources),
                    "model_used": llm_response.get("model", "unknown"),
                    "tokens_used": llm_response.get("usage", {}).get("total_tokens", 0)
                }
            }
            
            # Add error information if present
            if "error" in llm_response:
                response["error"] = llm_response["error"]
            
            logger.info(f"Query processed in {total_time:.3f}s with {len(sources)} sources")
            return response
            
        except Exception as e:
            logger.error(f"Error processing query: {str(e)}")
            return {
                "answer": "I encountered an error while processing your question. Please try again or contact support if the problem persists.",
                "error": str(e),
                "query": query,
                "sources": [],
                "metadata": {
                    "total_time": time.time() - start_time,
                    "error_occurred": True
                }
            }
    
    def get_conversation_history(self) -> List[Dict[str, str]]:
        """
        Get the current conversation history.
        
        Returns:
            List[Dict[str, str]]: Conversation history
        """
        return self.conversation_history.copy()
    
    def clear_conversation_history(self) -> None:
        """Clear the conversation history."""
        self.conversation_history.clear()
        logger.info("Conversation history cleared")
    
    def get_system_status(self) -> Dict[str, Any]:
        """
        Get the current status of the RAG pipeline.
        
        Returns:
            Dict[str, Any]: System status information
        """
        try:
            status = {
                "initialized": self.is_initialized,
                "conversation_length": len(self.conversation_history),
                "retriever_stats": self.retriever.get_retrieval_stats() if self.is_initialized else {},
                "llm_model": self.llm_client.model,
                "settings": {
                    "max_tokens": settings.MAX_TOKENS,
                    "temperature": settings.TEMPERATURE,
                    "top_k_results": settings.TOP_K_RESULTS,
                    "similarity_threshold": settings.SIMILARITY_THRESHOLD
                }
            }
            return status
        except Exception as e:
            logger.error(f"Error getting system status: {str(e)}")
            return {"error": str(e), "initialized": False}
    
    def batch_process_queries(self, queries: List[str]) -> List[Dict[str, Any]]:
        """
        Process multiple queries in batch.
        
        Args:
            queries (List[str]): List of queries to process
            
        Returns:
            List[Dict[str, Any]]: List of responses
        """
        try:
            logger.info(f"Processing {len(queries)} queries in batch")
            responses = []
            
            for i, query in enumerate(queries):
                logger.info(f"Processing batch query {i+1}/{len(queries)}")
                response = self.process_query(query, include_sources=False)
                responses.append(response)
            
            logger.info(f"Completed batch processing of {len(queries)} queries")
            return responses
            
        except Exception as e:
            logger.error(f"Error in batch processing: {str(e)}")
            return [{"error": str(e), "query": q} for q in queries]
    
    def suggest_follow_up_questions(self, query: str, response: str) -> List[str]:
        """
        Generate follow-up question suggestions based on the query and response.
        
        Args:
            query (str): Original query
            response (str): Generated response
            
        Returns:
            List[str]: List of follow-up question suggestions
        """
        try:
            # Simple implementation - could be enhanced with more sophisticated NLP
            follow_up_prompt = f"""Based on this question and answer, suggest 3 relevant follow-up questions:

Question: {query}
Answer: {response}

Please provide 3 concise follow-up questions that would naturally flow from this conversation:"""
            
            llm_response = self.llm_client.generate_response(
                messages=[{"role": "user", "content": follow_up_prompt}],
                temperature=0.7,
                max_tokens=200
            )
            
            # Parse the response to extract questions
            content = llm_response.get("content", "")
            questions = []
            
            for line in content.split('\n'):
                line = line.strip()
                if line and (line.startswith('1.') or line.startswith('2.') or line.startswith('3.') or line.startswith('-')):
                    # Clean up the question
                    question = line.split('.', 1)[-1].strip() if '.' in line else line.strip('- ')
                    if question and question.endswith('?'):
                        questions.append(question)
            
            return questions[:3]  # Return at most 3 questions
            
        except Exception as e:
            logger.error(f"Error generating follow-up questions: {str(e)}")
            return []