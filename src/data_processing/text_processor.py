"""
Text Processing Module

Handles text preprocessing, chunking, and cleaning for RAG pipeline.
"""

import re
import logging
from typing import List, Dict, Any, Optional
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
import tiktoken

from src.config.settings import settings

logger = logging.getLogger(__name__)

class TextProcessor:
    """
    Text processor for cleaning, chunking, and preparing documents for embedding.
    """
    
    def __init__(self):
        """Initialize the text processor."""
        self.chunk_size = settings.CHUNK_SIZE
        self.chunk_overlap = settings.CHUNK_OVERLAP
        self.encoding = tiktoken.get_encoding("cl100k_base")  # GPT-3.5/4 encoding
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=self._count_tokens,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def process_documents(self, documents: List[Dict[str, Any]]) -> List[Document]:
        """
        Process a list of document dictionaries into LangChain Document objects.
        
        Args:
            documents (List[Dict[str, Any]]): List of document dictionaries
            
        Returns:
            List[Document]: List of processed LangChain Document objects
        """
        processed_docs = []
        
        for doc in documents:
            try:
                processed_chunks = self.process_document(doc)
                processed_docs.extend(processed_chunks)
                logger.info(f"Processed {len(processed_chunks)} chunks from {doc['metadata']['filename']}")
            except Exception as e:
                logger.error(f"Error processing document {doc.get('metadata', {}).get('filename', 'unknown')}: {str(e)}")
        
        logger.info(f"Total processed documents: {len(processed_docs)}")
        return processed_docs
    
    def process_document(self, document: Dict[str, Any]) -> List[Document]:
        """
        Process a single document into chunks.
        
        Args:
            document (Dict[str, Any]): Document dictionary with content and metadata
            
        Returns:
            List[Document]: List of chunked LangChain Document objects
        """
        content = document.get('content', '')
        metadata = document.get('metadata', {})
        
        # Clean the text
        cleaned_content = self.clean_text(content)
        
        if not cleaned_content.strip():
            logger.warning(f"No content after cleaning for {metadata.get('filename', 'unknown')}")
            return []
        
        # Split into chunks
        chunks = self.text_splitter.split_text(cleaned_content)
        
        # Create Document objects with enhanced metadata
        documents = []
        for i, chunk in enumerate(chunks):
            if chunk.strip():  # Only add non-empty chunks
                chunk_metadata = metadata.copy()
                chunk_metadata.update({
                    'chunk_id': i,
                    'total_chunks': len(chunks),
                    'chunk_tokens': self._count_tokens(chunk),
                    'chunk_chars': len(chunk)
                })
                
                documents.append(Document(
                    page_content=chunk,
                    metadata=chunk_metadata
                ))
        
        return documents
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text content.
        
        Args:
            text (str): Raw text content
            
        Returns:
            str: Cleaned text content
        """
        if not text:
            return ""
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)\[\]\{\}\"\'\/]', '', text)
        
        # Remove multiple consecutive punctuation
        text = re.sub(r'[\.]{3,}', '...', text)
        text = re.sub(r'[!]{2,}', '!', text)
        text = re.sub(r'[\?]{2,}', '?', text)
        
        # Normalize line breaks
        text = re.sub(r'\n+', '\n', text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def _count_tokens(self, text: str) -> int:
        """
        Count tokens in text using tiktoken encoding.
        
        Args:
            text (str): Text to count tokens for
            
        Returns:
            int: Number of tokens
        """
        try:
            return len(self.encoding.encode(text))
        except Exception:
            # Fallback to character count / 4 (rough estimate)
            return len(text) // 4
    
    def extract_key_phrases(self, text: str, max_phrases: int = 10) -> List[str]:
        """
        Extract key phrases from text (simple implementation).
        
        Args:
            text (str): Text to extract phrases from
            max_phrases (int): Maximum number of phrases to return
            
        Returns:
            List[str]: List of key phrases
        """
        # Simple keyword extraction based on frequency
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        
        # Count word frequency
        word_freq = {}
        for word in words:
            if word not in ['the', 'and', 'or', 'but', 'for', 'nor', 'yet', 'so']:  # Basic stopwords
                word_freq[word] = word_freq.get(word, 0) + 1
        
        # Sort by frequency and return top phrases
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return [word for word, freq in sorted_words[:max_phrases]]
    
    def summarize_chunk_stats(self, documents: List[Document]) -> Dict[str, Any]:
        """
        Generate statistics about processed chunks.
        
        Args:
            documents (List[Document]): List of processed documents
            
        Returns:
            Dict[str, Any]: Statistics dictionary
        """
        if not documents:
            return {}
        
        total_chunks = len(documents)
        total_tokens = sum(doc.metadata.get('chunk_tokens', 0) for doc in documents)
        total_chars = sum(doc.metadata.get('chunk_chars', 0) for doc in documents)
        
        # Get unique sources
        sources = set(doc.metadata.get('filename', 'unknown') for doc in documents)
        
        return {
            'total_chunks': total_chunks,
            'total_tokens': total_tokens,
            'total_characters': total_chars,
            'average_tokens_per_chunk': total_tokens / total_chunks if total_chunks > 0 else 0,
            'average_chars_per_chunk': total_chars / total_chunks if total_chunks > 0 else 0,
            'unique_sources': len(sources),
            'source_files': list(sources)
        }