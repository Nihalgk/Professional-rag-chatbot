"""
Data Loader for RAG using LlamaIndex SimpleDirectoryReader

This module provides a data loader that uses LlamaIndex's SimpleDirectoryReader
to handle PDFs, text files, and markdown files for the RAG chatbot system.
"""

import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
import os

from llama_index.core import SimpleDirectoryReader, Document

from src.config.settings import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

class RAGDataLoader:
    """
    Data loader for RAG system using LlamaIndex SimpleDirectoryReader.
    
    Supports PDF, text files, and markdown files with automatic file type detection
    and metadata extraction.
    """
    
    def __init__(self):
        """Initialize the RAG data loader."""
        self.supported_extensions = [".pdf", ".txt", ".md", ".markdown"]
        self.max_file_size = settings.MAX_FILE_SIZE_MB * 1024 * 1024  # Convert to bytes
        
        logger.info(f"RAGDataLoader initialized with supported extensions: {self.supported_extensions}")
    
    def load_documents(
        self, 
        input_dir: str,
        recursive: bool = True,
        exclude_patterns: Optional[List[str]] = None,
        required_exts: Optional[List[str]] = None
    ) -> List[Document]:
        """
        Load documents from a directory using LlamaIndex SimpleDirectoryReader.
        
        Args:
            input_dir (str): Path to the directory containing documents
            recursive (bool): Whether to search subdirectories recursively
            exclude_patterns (List[str], optional): File patterns to exclude
            required_exts (List[str], optional): Only load files with these extensions
            
        Returns:
            List[Document]: List of LlamaIndex Document objects
        """
        try:
            input_path = Path(input_dir)
            
            if not input_path.exists():
                logger.error(f"Input directory does not exist: {input_dir}")
                return []
            
            if not input_path.is_dir():
                logger.error(f"Input path is not a directory: {input_dir}")
                return []
            
            # Set required extensions to supported ones if not specified
            if required_exts is None:
                required_exts = self.supported_extensions
            
            # Set default exclude patterns
            if exclude_patterns is None:
                exclude_patterns = [
                    "*.tmp", "*.temp", "*.log", "*.bak", "*.swp",
                    ".*", "__pycache__", "node_modules"
                ]
            
            logger.info(f"Loading documents from: {input_dir}")
            logger.info(f"Required extensions: {required_exts}")
            logger.info(f"Recursive: {recursive}")
            
            # Initialize SimpleDirectoryReader
            reader = SimpleDirectoryReader(
                input_dir=str(input_path),
                recursive=recursive,
                exclude=exclude_patterns,
                required_exts=required_exts
            )
            
            # Load documents
            documents = reader.load_data()
            
            # Post-process documents
            processed_documents = self._post_process_documents(documents, input_path)
            
            logger.info(f"Successfully loaded {len(processed_documents)} documents")
            return processed_documents
            
        except Exception as e:
            logger.error(f"Error loading documents from {input_dir}: {str(e)}")
            return []
    
    def load_single_file(self, file_path: str) -> Optional[Document]:
        """
        Load a single document file.
        
        Args:
            file_path (str): Path to the file to load
            
        Returns:
            Optional[Document]: LlamaIndex Document object or None if failed
        """
        try:
            file_path_obj = Path(file_path)
            
            if not file_path_obj.exists():
                logger.error(f"File does not exist: {file_path}")
                return None
            
            if not file_path_obj.is_file():
                logger.error(f"Path is not a file: {file_path}")
                return None
            
            # Check file extension
            if file_path_obj.suffix.lower() not in self.supported_extensions:
                logger.warning(f"Unsupported file extension: {file_path_obj.suffix}")
                return None
            
            # Check file size
            if file_path_obj.stat().st_size > self.max_file_size:
                logger.warning(f"File exceeds maximum size: {file_path}")
                return None
            
            logger.info(f"Loading single file: {file_path}")
            
            # Use SimpleDirectoryReader for single file
            reader = SimpleDirectoryReader(
                input_files=[str(file_path_obj)]
            )
            
            documents = reader.load_data()
            
            if not documents:
                logger.warning(f"No content extracted from file: {file_path}")
                return None
            
            # Post-process the document
            processed_doc = self._post_process_single_document(documents[0], file_path_obj)
            
            logger.info(f"Successfully loaded file: {file_path}")
            return processed_doc
            
        except Exception as e:
            logger.error(f"Error loading file {file_path}: {str(e)}")
            return None
    
    def _post_process_documents(self, documents: List[Document], base_path: Path) -> List[Document]:
        """
        Post-process loaded documents to add metadata and clean content.
        
        Args:
            documents (List[Document]): Raw documents from SimpleDirectoryReader
            base_path (Path): Base directory path for relative path calculation
            
        Returns:
            List[Document]: Processed documents with enhanced metadata
        """
        processed_docs = []
        
        for doc in documents:
            try:
                processed_doc = self._post_process_single_document(doc, base_path)
                if processed_doc:
                    processed_docs.append(processed_doc)
            except Exception as e:
                logger.error(f"Error post-processing document: {str(e)}")
                continue
        
        return processed_docs
    
    def _post_process_single_document(self, document: Document, base_path: Path) -> Optional[Document]:
        """
        Post-process a single document.
        
        Args:
            document (Document): Raw document from SimpleDirectoryReader
            base_path (Path): Base path for metadata calculation
            
        Returns:
            Optional[Document]: Processed document or None if processing failed
        """
        try:
            # Get file path from document metadata
            file_path = document.metadata.get('file_path', '')
            if not file_path:
                logger.warning("Document missing file_path in metadata")
                return None
            
            file_path_obj = Path(file_path)
            
            # Enhanced metadata
            enhanced_metadata = {
                # Original metadata
                **document.metadata,
                
                # File information
                'filename': file_path_obj.name,
                'file_stem': file_path_obj.stem,
                'file_extension': file_path_obj.suffix.lower(),
                'file_size': file_path_obj.stat().st_size if file_path_obj.exists() else 0,
                'relative_path': str(file_path_obj.relative_to(base_path)) if isinstance(base_path, Path) else file_path_obj.name,
                
                # Content information
                'content_length': len(document.text),
                'word_count': len(document.text.split()) if document.text else 0,
                'line_count': document.text.count('\n') + 1 if document.text else 0,
                
                # Processing information
                'loader_type': 'llama_index_simple_directory_reader',
                'supported_for_rag': True
            }
            
            # Add file type specific metadata
            if file_path_obj.suffix.lower() == '.pdf':
                enhanced_metadata['document_type'] = 'pdf'
            elif file_path_obj.suffix.lower() in ['.md', '.markdown']:
                enhanced_metadata['document_type'] = 'markdown'
            elif file_path_obj.suffix.lower() == '.txt':
                enhanced_metadata['document_type'] = 'text'
            
            # Clean and validate content
            cleaned_text = self._clean_document_text(document.text)
            
            if not cleaned_text or len(cleaned_text.strip()) < 10:
                logger.warning(f"Document has insufficient content: {file_path_obj.name}")
                return None
            
            # Create new document with enhanced metadata
            processed_document = Document(
                text=cleaned_text,
                metadata=enhanced_metadata,
                doc_id=document.doc_id
            )
            
            return processed_document
            
        except Exception as e:
            logger.error(f"Error in post-processing single document: {str(e)}")
            return None
    
    def _clean_document_text(self, text: str) -> str:
        """
        Clean document text content.
        
        Args:
            text (str): Raw text content
            
        Returns:
            str: Cleaned text content
        """
        if not text:
            return ""
        
        # Basic text cleaning
        # Remove excessive whitespace
        import re
        
        # Normalize line breaks
        text = re.sub(r'\r\n|\r', '\n', text)
        
        # Remove excessive blank lines (more than 2 consecutive)
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Remove excessive spaces
        text = re.sub(r' {2,}', ' ', text)
        
        # Remove leading/trailing whitespace from lines
        lines = [line.strip() for line in text.split('\n')]
        text = '\n'.join(lines)
        
        # Remove leading/trailing whitespace from entire text
        text = text.strip()
        
        return text
    
    def get_supported_extensions(self) -> List[str]:
        """
        Get list of supported file extensions.
        
        Returns:
            List[str]: List of supported file extensions
        """
        return self.supported_extensions.copy()
    
    def validate_file(self, file_path: str) -> Dict[str, Any]:
        """
        Validate if a file can be processed.
        
        Args:
            file_path (str): Path to the file to validate
            
        Returns:
            Dict[str, Any]: Validation result with status and details
        """
        try:
            file_path_obj = Path(file_path)
            
            result = {
                'valid': False,
                'file_path': str(file_path_obj),
                'filename': file_path_obj.name,
                'issues': []
            }
            
            # Check if file exists
            if not file_path_obj.exists():
                result['issues'].append('File does not exist')
                return result
            
            # Check if it's a file
            if not file_path_obj.is_file():
                result['issues'].append('Path is not a file')
                return result
            
            # Check file extension
            if file_path_obj.suffix.lower() not in self.supported_extensions:
                result['issues'].append(f'Unsupported file extension: {file_path_obj.suffix}')
                return result
            
            # Check file size
            file_size = file_path_obj.stat().st_size
            if file_size > self.max_file_size:
                result['issues'].append(f'File size ({file_size} bytes) exceeds maximum ({self.max_file_size} bytes)')
                return result
            
            if file_size == 0:
                result['issues'].append('File is empty')
                return result
            
            # If we get here, file is valid
            result['valid'] = True
            result['file_size'] = file_size
            result['file_extension'] = file_path_obj.suffix.lower()
            
            return result
            
        except Exception as e:
            return {
                'valid': False,
                'file_path': file_path,
                'issues': [f'Validation error: {str(e)}']
            }
    
    def get_document_stats(self, documents: List[Document]) -> Dict[str, Any]:
        """
        Get statistics about loaded documents.
        
        Args:
            documents (List[Document]): List of documents to analyze
            
        Returns:
            Dict[str, Any]: Document statistics
        """
        if not documents:
            return {
                'total_documents': 0,
                'total_characters': 0,
                'total_words': 0,
                'document_types': {},
                'average_document_length': 0
            }
        
        stats = {
            'total_documents': len(documents),
            'total_characters': 0,
            'total_words': 0,
            'document_types': {},
            'file_extensions': {},
            'average_document_length': 0,
            'min_document_length': float('inf'),
            'max_document_length': 0
        }
        
        for doc in documents:
            # Content stats
            doc_length = len(doc.text) if doc.text else 0
            word_count = len(doc.text.split()) if doc.text else 0
            
            stats['total_characters'] += doc_length
            stats['total_words'] += word_count
            
            # Document length stats
            stats['min_document_length'] = min(stats['min_document_length'], doc_length)
            stats['max_document_length'] = max(stats['max_document_length'], doc_length)
            
            # Document type stats
            doc_type = doc.metadata.get('document_type', 'unknown')
            stats['document_types'][doc_type] = stats['document_types'].get(doc_type, 0) + 1
            
            # File extension stats
            file_ext = doc.metadata.get('file_extension', 'unknown')
            stats['file_extensions'][file_ext] = stats['file_extensions'].get(file_ext, 0) + 1
        
        # Calculate averages
        if stats['total_documents'] > 0:
            stats['average_document_length'] = stats['total_characters'] / stats['total_documents']
            stats['average_words_per_document'] = stats['total_words'] / stats['total_documents']
        
        # Handle edge case for min length
        if stats['min_document_length'] == float('inf'):
            stats['min_document_length'] = 0
        
        return stats