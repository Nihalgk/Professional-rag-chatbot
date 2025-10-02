#!/usr/bin/env python3
"""
Build Initial Document Index

This script processes documents in data/raw/ and creates the initial FAISS vector index.
Run this before using the chatbot for the first time or when adding new documents.
"""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.config.settings import settings
from src.data_processing.document_loader import DocumentLoader
from src.retrieval.vector_store import VectorStore
from src.utils.logger import setup_logger

def build_index():
    """Build the document index from files in data/raw/"""
    
    logger = setup_logger()
    logger.info("=== Building Document Index ===")
    
    # Check if documents exist
    raw_data_path = Path("data/raw")
    if not raw_data_path.exists():
        logger.error("data/raw/ directory not found!")
        return False
    
    # Get list of files
    supported_extensions = ['.txt', '.md', '.pdf', '.docx', '.html', '.csv', '.xlsx', '.json']
    document_files = []
    
    for ext in supported_extensions:
        document_files.extend(raw_data_path.glob(f"*{ext}"))
    
    if not document_files:
        logger.error("No supported documents found in data/raw/")
        logger.info(f"Supported formats: {', '.join(supported_extensions)}")
        return False
    
    logger.info(f"Found {len(document_files)} documents to process:")
    for doc in document_files:
        logger.info(f"  - {doc.name}")
    
    try:
        # Initialize components
        logger.info("Initializing document loader...")
        doc_loader = DocumentLoader()
        
        logger.info("Initializing vector store...")
        vector_store = VectorStore()
        
        # Process documents
        logger.info("Processing documents...")
        documents = []
        
        for doc_path in document_files:
            logger.info(f"Processing {doc_path.name}...")
            try:
                # Load and process document
                processed_doc = doc_loader.load_document(str(doc_path))
                if processed_doc:
                    documents.append(processed_doc)
                    logger.info(f"  ✓ Loaded document {doc_path.name}")
                else:
                    logger.warning(f"  ⚠ No content extracted from {doc_path.name}")
            except Exception as e:
                logger.error(f"  ✗ Failed to process {doc_path.name}: {e}")
                continue
        
        if not documents:
            logger.error("No documents were successfully processed!")
            return False
        
        logger.info(f"Total document chunks to index: {len(documents)}")
        
        # Create embeddings and build index
        logger.info("Creating embeddings and building FAISS index...")
        success = vector_store.add_documents(documents)
        
        if success:
            logger.info(f"✓ Successfully built index at {settings.VECTOR_DB_PATH}")
            logger.info(f"✓ Index contains {len(documents)} document chunks")
            logger.info("✓ Ready to use the chatbot!")
            return True
        else:
            logger.error("✗ Failed to build index")
            return False
            
    except Exception as e:
        logger.error(f"Error building index: {e}")
        return False

def check_existing_index():
    """Check if an index already exists"""
    index_path = Path(settings.VECTOR_DB_PATH)
    if index_path.exists():
        index_files = list(index_path.glob("*"))
        if index_files:
            return True, len(index_files)
    return False, 0

def main():
    """Main function"""
    print("🔍 Document Index Builder")
    print("=" * 50)
    
    # Check for existing index
    has_index, file_count = check_existing_index()
    
    if has_index:
        print(f"⚠️  Existing index found at {settings.VECTOR_DB_PATH}")
        print(f"   Contains {file_count} files")
        
        response = input("\nDo you want to rebuild the index? (y/N): ").strip().lower()
        if response not in ['y', 'yes']:
            print("✓ Keeping existing index")
            return 0
        
        # Remove existing index
        import shutil
        print("🗑️  Removing existing index...")
        shutil.rmtree(settings.VECTOR_DB_PATH)
    
    # Build new index
    success = build_index()
    
    if success:
        print("\n🎉 Index built successfully!")
        print("\nNext steps:")
        print("1. Run: python app.py")
        print("2. Open: http://localhost:8501")
        print("3. Start chatting with your documents!")
        return 0
    else:
        print("\n❌ Failed to build index")
        print("\nTroubleshooting:")
        print("1. Check that documents exist in data/raw/")
        print("2. Verify API keys in .env file")
        print("3. Ensure internet connection for embeddings")
        return 1

if __name__ == "__main__":
    sys.exit(main())