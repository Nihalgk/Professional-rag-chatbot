"""
Document Loader Module

Handles loading and parsing of various document formats including PDF, DOCX, TXT, and more.
"""

import os
import json
from typing import List, Dict, Any, Optional
from pathlib import Path
import logging

# Document processing imports
import PyPDF2
from docx import Document
import pandas as pd
from bs4 import BeautifulSoup
import markdown

from src.config.settings import settings

logger = logging.getLogger(__name__)

class DocumentLoader:
    """
    Document loader that handles multiple file formats.
    
    Supports: PDF, DOCX, TXT, MD, HTML, CSV, XLSX, JSON
    """
    
    def __init__(self):
        """Initialize the document loader."""
        self.supported_extensions = settings.SUPPORTED_FILE_TYPES
        self.max_file_size = settings.MAX_FILE_SIZE_MB * 1024 * 1024  # Convert to bytes
    
    def load_documents(self, directory: str) -> List[Dict[str, Any]]:
        """
        Load all supported documents from a directory.
        
        Args:
            directory (str): Path to the directory containing documents
            
        Returns:
            List[Dict[str, Any]]: List of document dictionaries with metadata
        """
        documents = []
        directory_path = Path(directory)
        
        if not directory_path.exists():
            logger.warning(f"Directory {directory} does not exist")
            return documents
        
        for file_path in directory_path.rglob("*"):
            if file_path.is_file() and self._is_supported_file(file_path):
                try:
                    doc = self.load_document(str(file_path))
                    if doc:
                        documents.append(doc)
                        logger.info(f"Loaded document: {file_path.name}")
                except Exception as e:
                    logger.error(f"Failed to load {file_path}: {str(e)}")
        
        logger.info(f"Loaded {len(documents)} documents from {directory}")
        return documents
    
    def load_document(self, file_path: str) -> Optional[Dict[str, Any]]:
        """
        Load a single document.
        
        Args:
            file_path (str): Path to the document file
            
        Returns:
            Optional[Dict[str, Any]]: Document dictionary or None if failed
        """
        file_path = Path(file_path)
        
        # Check file size
        if file_path.stat().st_size > self.max_file_size:
            logger.warning(f"File {file_path.name} exceeds maximum size limit")
            return None
        
        # Get file extension
        extension = file_path.suffix.lower()
        
        # Load content based on file type
        try:
            if extension == '.pdf':
                content = self._load_pdf(file_path)
            elif extension == '.docx':
                content = self._load_docx(file_path)
            elif extension == '.txt':
                content = self._load_text(file_path)
            elif extension == '.md':
                content = self._load_markdown(file_path)
            elif extension == '.html':
                content = self._load_html(file_path)
            elif extension == '.csv':
                content = self._load_csv(file_path)
            elif extension in ['.xlsx', '.xls']:
                content = self._load_excel(file_path)
            elif extension == '.json':
                content = self._load_json(file_path)
            else:
                logger.warning(f"Unsupported file type: {extension}")
                return None
            
            if not content:
                logger.warning(f"No content extracted from {file_path.name}")
                return None
            
            # Create document dictionary
            document = {
                'content': content,
                'metadata': {
                    'source': str(file_path),
                    'filename': file_path.name,
                    'file_type': extension,
                    'file_size': file_path.stat().st_size,
                    'modified_time': file_path.stat().st_mtime,
                }
            }
            
            return document
            
        except Exception as e:
            logger.error(f"Error loading {file_path}: {str(e)}")
            return None
    
    def _is_supported_file(self, file_path: Path) -> bool:
        """Check if file type is supported."""
        return file_path.suffix.lower() in self.supported_extensions
    
    def _load_pdf(self, file_path: Path) -> str:
        """Load content from PDF file."""
        content = ""
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                content += page.extract_text() + "\n"
        return content.strip()
    
    def _load_docx(self, file_path: Path) -> str:
        """Load content from DOCX file."""
        doc = Document(file_path)
        content = ""
        for paragraph in doc.paragraphs:
            content += paragraph.text + "\n"
        return content.strip()
    
    def _load_text(self, file_path: Path) -> str:
        """Load content from text file."""
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
            return file.read().strip()
    
    def _load_markdown(self, file_path: Path) -> str:
        """Load content from Markdown file."""
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
            md_content = file.read()
            # Convert markdown to HTML then extract text
            html = markdown.markdown(md_content)
            soup = BeautifulSoup(html, 'html.parser')
            return soup.get_text().strip()
    
    def _load_html(self, file_path: Path) -> str:
        """Load content from HTML file."""
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
            soup = BeautifulSoup(file.read(), 'html.parser')
            return soup.get_text().strip()
    
    def _load_csv(self, file_path: Path) -> str:
        """Load content from CSV file."""
        df = pd.read_csv(file_path)
        return df.to_string(index=False)
    
    def _load_excel(self, file_path: Path) -> str:
        """Load content from Excel file."""
        df = pd.read_excel(file_path)
        return df.to_string(index=False)
    
    def _load_json(self, file_path: Path) -> str:
        """Load content from JSON file."""
        with open(file_path, 'r', encoding='utf-8') as file:
            data = json.load(file)
            return json.dumps(data, indent=2)