"""
LLM Client Module

Handles communication with Large Language Models (Perplexity API).
"""

import logging
from typing import Dict, Any, Optional, List
from llama_index.llms.perplexity import Perplexity

from src.config.settings import settings

logger = logging.getLogger(__name__)

class LLMClient:
    """
    Client for interacting with Perplexity's LLM models.
    """
    
    def __init__(self):
        """Initialize the Perplexity LLM client."""
        self.client = Perplexity(
            api_key=settings.PERPLEXITY_API_KEY,
            model=settings.PERPLEXITY_MODEL,
            temperature=settings.TEMPERATURE,
            max_tokens=settings.MAX_TOKENS
        )
        self.model = settings.PERPLEXITY_MODEL
        self.max_tokens = settings.MAX_TOKENS
        self.temperature = settings.TEMPERATURE
        
        logger.info(f"Perplexity LLM client initialized with model: {self.model}")
    
    def _format_messages_to_prompt(self, messages: List[Dict[str, str]]) -> str:
        """Convert chat messages to a single prompt for Perplexity."""
        prompt_parts = []
        
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            
            if role == "system":
                prompt_parts.append(f"System: {content}")
            elif role == "user":
                prompt_parts.append(f"User: {content}")
            elif role == "assistant":
                prompt_parts.append(f"Assistant: {content}")
        
        return "\n\n".join(prompt_parts) + "\n\nAssistant:"
    
    def generate_response(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate a response using the LLM.
        
        Args:
            messages (List[Dict[str, str]]): List of message dictionaries
            temperature (float, optional): Sampling temperature
            max_tokens (int, optional): Maximum tokens to generate
            system_prompt (str, optional): System prompt to prepend
            
        Returns:
            Dict[str, Any]: Response dictionary with content and metadata
        """
        try:
            # Prepare messages
            formatted_messages = []
            
            # Add system prompt if provided
            if system_prompt:
                formatted_messages.append({
                    "role": "system",
                    "content": system_prompt
                })
            
            # Add user messages
            formatted_messages.extend(messages)
            
            # Set parameters
            temperature = temperature or self.temperature
            max_tokens = max_tokens or self.max_tokens
            
            logger.info(f"Generating response with {len(formatted_messages)} messages")
            
            # Convert messages to prompt format for Perplexity
            prompt_text = self._format_messages_to_prompt(formatted_messages)
            
            # Make Perplexity API call
            response = self.client.complete(prompt_text)
            
            # Extract response content
            content = response.text
            
            # Prepare response metadata
            response_data = {
                "content": content,
                "model": self.model,
                "usage": {
                    "prompt_tokens": getattr(response, 'prompt_tokens', 0),
                    "completion_tokens": getattr(response, 'completion_tokens', 0),
                    "total_tokens": getattr(response, 'total_tokens', 0)
                },
                "finish_reason": "stop",
                "temperature": temperature,
                "max_tokens": max_tokens
            }
            
            logger.info(f"Generated response from Perplexity")
            return response_data
            
        except Exception as e:
            logger.error(f"Error generating LLM response: {str(e)}")
            return {
                "content": "I apologize, but I encountered an error while processing your request. Please try again.",
                "error": str(e),
                "model": self.model
            }
    
    def generate_rag_response(
        self,
        query: str,
        context: str,
        conversation_history: Optional[List[Dict[str, str]]] = None
    ) -> Dict[str, Any]:
        """
        Generate a RAG response using query and retrieved context.
        
        Args:
            query (str): User query
            context (str): Retrieved context from documents
            conversation_history (List[Dict[str, str]], optional): Previous conversation
            
        Returns:
            Dict[str, Any]: Response dictionary
        """
        try:
            # Create system prompt for RAG
            system_prompt = self._create_rag_system_prompt()
            
            # Create user message with context and query
            user_message = self._create_rag_user_message(query, context)
            
            # Prepare messages
            messages = []
            
            # Add conversation history if provided
            if conversation_history:
                messages.extend(conversation_history[-6:])  # Keep last 6 messages for context
            
            # Add current query
            messages.append({
                "role": "user",
                "content": user_message
            })
            
            # Generate response
            response = self.generate_response(
                messages=messages,
                system_prompt=system_prompt
            )
            
            # Add RAG-specific metadata
            response["rag_context_length"] = len(context)
            response["query"] = query
            
            return response
            
        except Exception as e:
            logger.error(f"Error generating RAG response: {str(e)}")
            return {
                "content": "I apologize, but I encountered an error while processing your question. Please try again.",
                "error": str(e),
                "query": query
            }
    
    def summarize_text(self, text: str, max_length: int = 200) -> str:
        """
        Summarize a given text.
        
        Args:
            text (str): Text to summarize
            max_length (int): Maximum length of summary
            
        Returns:
            str: Summarized text
        """
        try:
            messages = [{
                "role": "user",
                "content": f"Please provide a concise summary of the following text in no more than {max_length} words:\n\n{text}"
            }]
            
            response = self.generate_response(
                messages=messages,
                temperature=0.3,  # Lower temperature for more focused summaries
                max_tokens=max_length * 2  # Account for token estimation
            )
            
            return response.get("content", text[:max_length])
            
        except Exception as e:
            logger.error(f"Error summarizing text: {str(e)}")
            return text[:max_length] + "..." if len(text) > max_length else text
    
    def _create_rag_system_prompt(self) -> str:
        """Create system prompt for RAG responses."""
        return """You are a helpful AI assistant that answers questions based on the provided context. 

Guidelines:
1. Answer questions using the information from the provided context
2. If the context doesn't contain enough information to answer the question, say so clearly
3. Be accurate and cite specific information from the context when possible
4. If asked about something not in the context, explain that you can only answer based on the provided information
5. Keep your responses concise but comprehensive
6. Maintain a professional and helpful tone

Remember: Only use information from the provided context to answer questions."""
    
    def _create_rag_user_message(self, query: str, context: str) -> str:
        """Create user message combining query and context."""
        return f"""Context information:
{context}

Question: {query}

Please answer the question based on the context provided above."""
    
    def validate_api_key(self) -> bool:
        """
        Validate the Perplexity API key.
        
        Returns:
            bool: True if valid, False otherwise
        """
        try:
            # Check if API key is present and has correct format
            from src.config.settings import settings
            if not settings.PERPLEXITY_API_KEY or settings.PERPLEXITY_API_KEY == "pplx-your-api-key-here":
                logger.warning("Perplexity API key not configured")
                return False
            
            # For now, skip actual API validation to avoid startup issues
            # The key will be validated when first used
            logger.info("Perplexity API key format validation successful")
            return True
            
        except Exception as e:
            logger.error(f"Perplexity API key validation failed: {str(e)}")
            return False
    
    def get_available_models(self) -> List[str]:
        """
        Get list of available Perplexity models.
        
        Returns:
            List[str]: List of available model names
        """
        # Perplexity available models
        available_models = [
            "llama-3.1-sonar-small-128k-online",
            "llama-3.1-sonar-large-128k-online",
            "llama-3.1-sonar-huge-128k-online",
            "llama-3.1-8b-instruct",
            "llama-3.1-70b-instruct"
        ]
        
        logger.info(f"Available Perplexity models: {available_models}")
        return available_models