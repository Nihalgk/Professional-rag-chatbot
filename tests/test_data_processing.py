"""
Tests for Data Processing Module

Test cases for document loading and text processing functionality.
"""

import pytest
import tempfile
import json
from pathlib import Path
from unittest.mock import Mock, patch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.data_processing.document_loader import DocumentLoader
from src.data_processing.text_processor import TextProcessor

class TestDocumentLoader:
    """Test cases for DocumentLoader class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.loader = DocumentLoader()
        self.temp_dir = tempfile.mkdtemp()
    
    def test_init(self):
        """Test DocumentLoader initialization."""
        assert self.loader is not None
        assert self.loader.supported_extensions is not None
        assert self.loader.max_file_size > 0
    
    def test_is_supported_file(self):
        """Test file type support detection."""
        # Test supported file types
        assert self.loader._is_supported_file(Path("test.pdf"))
        assert self.loader._is_supported_file(Path("test.txt"))
        assert self.loader._is_supported_file(Path("test.docx"))
        
        # Test unsupported file types
        assert not self.loader._is_supported_file(Path("test.exe"))
        assert not self.loader._is_supported_file(Path("test.bin"))
    
    def test_load_text_file(self):
        """Test loading text files."""
        # Create test text file
        test_file = Path(self.temp_dir) / "test.txt"
        test_content = "This is a test document with some content."
        test_file.write_text(test_content, encoding="utf-8")
        
        # Load document
        document = self.loader.load_document(str(test_file))
        
        assert document is not None
        assert document["content"] == test_content
        assert document["metadata"]["filename"] == "test.txt"
        assert document["metadata"]["file_type"] == ".txt"
    
    def test_load_json_file(self):
        """Test loading JSON files."""
        # Create test JSON file
        test_file = Path(self.temp_dir) / "test.json"
        test_data = {"key": "value", "number": 42, "list": [1, 2, 3]}
        test_file.write_text(json.dumps(test_data), encoding="utf-8")
        
        # Load document
        document = self.loader.load_document(str(test_file))
        
        assert document is not None
        assert "key" in document["content"]
        assert "value" in document["content"]
        assert document["metadata"]["file_type"] == ".json"
    
    def test_load_nonexistent_file(self):
        """Test loading non-existent file."""
        document = self.loader.load_document("nonexistent.txt")
        assert document is None
    
    def test_load_documents_from_directory(self):
        """Test loading multiple documents from directory."""
        # Create test files
        test_dir = Path(self.temp_dir) / "test_docs"
        test_dir.mkdir()
        
        (test_dir / "doc1.txt").write_text("Content 1")
        (test_dir / "doc2.txt").write_text("Content 2")
        (test_dir / "unsupported.exe").write_bytes(b"binary content")
        
        # Load documents
        documents = self.loader.load_documents(str(test_dir))
        
        assert len(documents) == 2  # Only supported files
        assert all("content" in doc for doc in documents)
        assert all("metadata" in doc for doc in documents)

class TestTextProcessor:
    """Test cases for TextProcessor class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.processor = TextProcessor()
    
    def test_init(self):
        """Test TextProcessor initialization."""
        assert self.processor is not None
        assert self.processor.chunk_size > 0
        assert self.processor.chunk_overlap >= 0
        assert self.processor.text_splitter is not None
    
    def test_clean_text(self):
        """Test text cleaning functionality."""
        dirty_text = "  This   is  a   test  with   excessive   whitespace  \n\n\n  "
        clean_text = self.processor.clean_text(dirty_text)
        
        assert clean_text == "This is a test with excessive whitespace"
        assert not clean_text.startswith(" ")
        assert not clean_text.endswith(" ")
    
    def test_clean_text_with_special_chars(self):
        """Test text cleaning with special characters."""
        dirty_text = "Text with weird chars: ℃ ™ ® and multiple dots....."
        clean_text = self.processor.clean_text(dirty_text)
        
        assert "..." in clean_text  # Should normalize to 3 dots
        assert len(clean_text) > 0
    
    def test_process_document(self):
        """Test document processing."""
        # Create test document
        test_doc = {
            "content": "This is a test document. " * 100,  # Long enough to create chunks
            "metadata": {
                "filename": "test.txt",
                "file_type": ".txt"
            }
        }
        
        # Process document
        processed_docs = self.processor.process_document(test_doc)
        
        assert len(processed_docs) > 0
        assert all(hasattr(doc, 'page_content') for doc in processed_docs)
        assert all(hasattr(doc, 'metadata') for doc in processed_docs)
        assert all(doc.metadata.get('chunk_id') is not None for doc in processed_docs)
    
    def test_process_empty_document(self):
        """Test processing empty document."""
        empty_doc = {
            "content": "",
            "metadata": {"filename": "empty.txt"}
        }
        
        processed_docs = self.processor.process_document(empty_doc)
        assert len(processed_docs) == 0
    
    def test_extract_key_phrases(self):
        """Test key phrase extraction."""
        text = "machine learning artificial intelligence deep learning neural networks"
        phrases = self.processor.extract_key_phrases(text, max_phrases=3)
        
        assert len(phrases) <= 3
        assert all(isinstance(phrase, str) for phrase in phrases)
        assert "machine" in phrases or "learning" in phrases
    
    def test_count_tokens(self):
        """Test token counting."""
        text = "This is a test sentence."
        token_count = self.processor._count_tokens(text)
        
        assert isinstance(token_count, int)
        assert token_count > 0
    
    def test_summarize_chunk_stats(self):
        """Test chunk statistics generation."""
        # Create mock documents
        mock_docs = []
        for i in range(3):
            mock_doc = Mock()
            mock_doc.metadata = {
                'chunk_tokens': 100,
                'chunk_chars': 400,
                'filename': f'test{i}.txt'
            }
            mock_docs.append(mock_doc)
        
        stats = self.processor.summarize_chunk_stats(mock_docs)
        
        assert stats['total_chunks'] == 3
        assert stats['total_tokens'] == 300
        assert stats['total_characters'] == 1200
        assert stats['unique_sources'] == 3

class TestIntegration:
    """Integration tests for data processing components."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.loader = DocumentLoader()
        self.processor = TextProcessor()
        self.temp_dir = tempfile.mkdtemp()
    
    def test_full_processing_pipeline(self):
        """Test complete document processing pipeline."""
        # Create test files
        test_dir = Path(self.temp_dir) / "integration_test"
        test_dir.mkdir()
        
        # Create various file types
        (test_dir / "doc1.txt").write_text("This is the first test document with some content.")
        (test_dir / "doc2.txt").write_text("This is the second test document with different content.")
        
        # Load documents
        documents = self.loader.load_documents(str(test_dir))
        assert len(documents) == 2
        
        # Process documents
        processed_docs = self.processor.process_documents(documents)
        assert len(processed_docs) >= 2  # At least one chunk per document
        
        # Verify processing
        for doc in processed_docs:
            assert hasattr(doc, 'page_content')
            assert hasattr(doc, 'metadata')
            assert len(doc.page_content) > 0
            assert 'filename' in doc.metadata
            assert 'chunk_id' in doc.metadata

if __name__ == "__main__":
    pytest.main([__file__])