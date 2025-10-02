"""
Retriever Module

High-level interface for document retrieval operations.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from langchain.schema import Document

from src.retrieval.vector_store import VectorStore
from src.config.settings import settings

logger = logging.getLogger(__name__)

class DocumentRetriever:
    """
    High-level document retriever that handles search operations and result processing.
    """
    
    def __init__(self, use_local_embeddings: bool = True):
        """Initialize the document retriever."""
        self.vector_store = VectorStore(use_local_embeddings=use_local_embeddings)
        self.max_results = settings.TOP_K_RESULTS
        self.similarity_threshold = settings.SIMILARITY_THRESHOLD
    
    def initialize(self) -> bool:
        """
        Initialize the retriever by loading the vector index.
        
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            success = self.vector_store.load_index()
            if success:
                logger.info("Document retriever initialized successfully")
            else:
                logger.warning("Failed to load vector index. Run indexing first.")
            return success
        except Exception as e:
            logger.error(f"Error initializing retriever: {str(e)}")
            return False
    
    def retrieve_documents(
        self, 
        query: str, 
        max_results: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        include_metadata: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query (str): Search query
            max_results (int, optional): Maximum number of results
            similarity_threshold (float, optional): Minimum similarity score
            include_metadata (bool): Whether to include document metadata
            
        Returns:
            List[Dict[str, Any]]: List of retrieved document information
        """
        try:
            if not query.strip():
                logger.warning("Empty query provided")
                return []
            
            max_results = max_results or self.max_results
            similarity_threshold = similarity_threshold or self.similarity_threshold
            
            logger.info(f"Retrieving documents for query: '{query[:50]}...'")
            
            # Perform similarity search
            search_results = self.vector_store.similarity_search(
                query=query,
                k=max_results,
                score_threshold=similarity_threshold
            )
            
            if not search_results:
                logger.info("No relevant documents found")
                return []
            
            # Process and format results
            retrieved_docs = []
            for i, (document, score) in enumerate(search_results):
                doc_info = {
                    'rank': i + 1,
                    'content': document.page_content,
                    'similarity_score': 1.0 - score,  # Convert distance back to similarity
                    'relevance_score': self._calculate_relevance_score(query, document, score)
                }
                
                if include_metadata:
                    doc_info['metadata'] = document.metadata
                
                retrieved_docs.append(doc_info)
            
            logger.info(f"Retrieved {len(retrieved_docs)} relevant documents")
            return retrieved_docs
            
        except Exception as e:
            logger.error(f"Error retrieving documents: {str(e)}")
            return []
    
    def get_context_for_query(
        self, 
        query: str, 
        max_context_length: int = 4000,
        max_results: Optional[int] = None
    ) -> str:
        """
        Get concatenated context from retrieved documents for a query.
        
        Args:
            query (str): Search query
            max_context_length (int): Maximum context length in characters
            max_results (int, optional): Maximum number of documents to retrieve
            
        Returns:
            str: Concatenated context string
        """
        try:
            retrieved_docs = self.retrieve_documents(
                query=query,
                max_results=max_results,
                include_metadata=False
            )
            
            if not retrieved_docs:
                return ""
            
            # Build context string
            context_parts = []
            current_length = 0
            
            for doc in retrieved_docs:
                content = doc['content']
                
                # Check if adding this content would exceed the limit
                if current_length + len(content) > max_context_length:
                    # Truncate the content to fit
                    remaining_space = max_context_length - current_length
                    if remaining_space > 100:  # Only add if we have reasonable space
                        content = content[:remaining_space - 3] + "..."
                        context_parts.append(content)
                    break
                
                context_parts.append(content)
                current_length += len(content) + 2  # +2 for separator
            
            context = "\n\n".join(context_parts)
            logger.info(f"Generated context of {len(context)} characters from {len(context_parts)} documents")
            
            return context
            
        except Exception as e:
            logger.error(f"Error generating context: {str(e)}")
            return ""
    
    def get_sources_for_query(self, query: str, max_results: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Get source information for retrieved documents.
        
        Args:
            query (str): Search query
            max_results (int, optional): Maximum number of results
            
        Returns:
            List[Dict[str, Any]]: List of source information
        """
        try:
            retrieved_docs = self.retrieve_documents(
                query=query,
                max_results=max_results,
                include_metadata=True
            )
            
            sources = []
            seen_sources = set()
            
            for doc in retrieved_docs:
                metadata = doc.get('metadata', {})
                source_key = (metadata.get('filename', 'unknown'), metadata.get('chunk_id', 0))
                
                if source_key not in seen_sources:
                    source_info = {
                        'filename': metadata.get('filename', 'unknown'),
                        'file_type': metadata.get('file_type', 'unknown'),
                        'chunk_id': metadata.get('chunk_id', 0),
                        'similarity_score': doc['similarity_score'],
                        'source_path': metadata.get('source', 'unknown')
                    }
                    sources.append(source_info)
                    seen_sources.add(source_key)
            
            return sources
            
        except Exception as e:
            logger.error(f"Error getting sources: {str(e)}")
            return []
    
    def _calculate_relevance_score(self, query: str, document: Document, similarity_score: float) -> float:
        """
        Calculate a relevance score combining similarity and other factors.
        
        Args:
            query (str): Original query
            document (Document): Retrieved document
            similarity_score (float): Similarity score from vector search
            
        Returns:
            float: Relevance score between 0 and 1
        """
        try:
            # Start with similarity score (converted from distance)
            relevance = 1.0 - similarity_score
            
            # Boost score for exact keyword matches
            query_words = set(query.lower().split())
            doc_words = set(document.page_content.lower().split())
            keyword_overlap = len(query_words.intersection(doc_words)) / len(query_words)
            
            # Combine scores (weighted average)
            final_score = 0.7 * relevance + 0.3 * keyword_overlap
            
            return min(1.0, max(0.0, final_score))
            
        except Exception:
            # Fallback to similarity score
            return max(0.0, 1.0 - similarity_score)
    
    def get_retrieval_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the retrieval system.
        
        Returns:
            Dict[str, Any]: Retrieval statistics
        """
        try:
            vector_stats = self.vector_store.get_index_stats()
            
            retrieval_stats = {
                'vector_store': vector_stats,
                'config': {
                    'max_results': self.max_results,
                    'similarity_threshold': self.similarity_threshold,
                    'embedding_model': settings.EMBEDDING_MODEL
                }
            }
            
            return retrieval_stats
            
        except Exception as e:
            logger.error(f"Error getting retrieval stats: {str(e)}")
            return {"error": str(e)}