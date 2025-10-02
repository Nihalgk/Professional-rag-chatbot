"""
Local Embeddings Module

Provides free local embeddings using SentenceTransformers instead of OpenAI.
"""

import logging
from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

class LocalEmbeddings:
    """
    Local embeddings using SentenceTransformers.
    Free alternative to OpenAI embeddings.
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize local embeddings model.
        
        Args:
            model_name: HuggingFace model name for embeddings
        """
        self.model_name = model_name
        self.model = None
        logger.info(f"Initializing local embeddings with model: {model_name}")
        
    def _load_model(self):
        """Load the embeddings model if not already loaded."""
        if self.model is None:
            logger.info("Loading local embeddings model...")
            self.model = SentenceTransformer(self.model_name)
            logger.info("Local embeddings model loaded successfully")
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple documents.
        
        Args:
            texts: List of text documents
            
        Returns:
            List of embedding vectors
        """
        self._load_model()
        logger.info(f"Generating embeddings for {len(texts)} documents")
        
        # Generate embeddings
        embeddings = self.model.encode(texts, convert_to_tensor=False)
        
        # Convert to list of lists
        return [embedding.tolist() for embedding in embeddings]
    
    def embed_query(self, text: str) -> List[float]:
        """
        Generate embedding for a single query.
        
        Args:
            text: Query text
            
        Returns:
            Embedding vector
        """
        self._load_model()
        logger.info("Generating embedding for query")
        
        # Generate embedding
        embedding = self.model.encode([text], convert_to_tensor=False)
        
        return embedding[0].tolist()
    
    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        """Async version of embed_documents."""
        return self.embed_documents(texts)
    
    async def aembed_query(self, text: str) -> List[float]:
        """Async version of embed_query."""
        return self.embed_query(text)