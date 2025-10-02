#!/usr/bin/env python3
"""
Simple Document Index Builder

Uses the existing RAG data loader to build the initial index.
"""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.data_loader import RAGDataLoader
from src.retrieval.vector_store import VectorStore
from src.utils.logger import setup_logger
from langchain.schema import Document

def main():
    """Build the document index using RAGDataLoader"""
    
    logger = setup_logger()
    print("🔍 Building Document Index")
    print("=" * 50)
    
    try:
        # Initialize the RAG data loader
        logger.info("Initializing RAG Data Loader...")
        data_loader = RAGDataLoader()
        
        # Load and process documents
        data_dir = Path("data/raw").absolute()
        logger.info(f"Loading documents from {data_dir}...")
        documents = data_loader.load_documents(str(data_dir))
        
        if not documents:
            print("❌ No documents found in data/raw/")
            print("\nPlease add supported documents to data/raw/:")
            print("- PDF files (.pdf)")
            print("- Word documents (.docx)")
            print("- Text files (.txt)")
            print("- Markdown files (.md)")
            print("- HTML files (.html)")
            print("- CSV files (.csv)")
            print("- Excel files (.xlsx)")
            print("- JSON files (.json)")
            return 1
        
        logger.info(f"✓ Loaded {len(documents)} document chunks")
        
        # Convert LlamaIndex Documents to LangChain Documents
        logger.info("Converting documents...")
        langchain_docs = []
        for doc in documents:
            langchain_doc = Document(
                page_content=doc.text,
                metadata=doc.metadata
            )
            langchain_docs.append(langchain_doc)
        
        # Create vector index with local embeddings
        logger.info("Creating vector embeddings with local embeddings...")
        vector_store = VectorStore(use_local_embeddings=True)
        success = vector_store.create_index(langchain_docs)
        
        if success:
            print(f"\n🎉 Successfully built index!")
            print(f"✓ Processed {len(documents)} document chunks")
            print(f"✓ Index saved to data/embeddings/")
            print("\nNext steps:")
            print("1. Run: python app.py")
            print("2. Open: http://localhost:8501")
            print("3. Start chatting with your documents!")
            return 0
        else:
            print("\n❌ Failed to create vector index")
            return 1
            
    except Exception as e:
        logger.error(f"Error building index: {e}")
        print(f"\n❌ Error: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main())