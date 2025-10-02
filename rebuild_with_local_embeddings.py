#!/usr/bin/env python3
"""
Rebuild Index with Local Embeddings

Rebuild the vector index using free local embeddings instead of OpenAI.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.data_loader import RAGDataLoader
from src.retrieval.vector_store import VectorStore
from langchain.schema import Document
from src.utils.logger import setup_logger

def main():
    """Rebuild index with local embeddings"""
    
    logger = setup_logger()
    print("🔄 Rebuilding Index with Local Embeddings")
    print("=" * 60)
    
    try:
        # Remove old index
        import shutil
        index_path = Path("data/embeddings")
        if index_path.exists():
            print("🗑️  Removing old OpenAI-based index...")
            shutil.rmtree(index_path)
            index_path.mkdir(parents=True, exist_ok=True)
        
        # Load documents
        print("📄 Loading documents...")
        data_loader = RAGDataLoader()
        data_dir = Path("data/raw").absolute()
        documents = data_loader.load_documents(str(data_dir))
        
        if not documents:
            print("❌ No documents found")
            return 1
        
        print(f"✅ Loaded {len(documents)} documents")
        
        # Convert to LangChain documents
        print("🔄 Converting documents...")
        langchain_docs = []
        for doc in documents:
            langchain_doc = Document(
                page_content=doc.text,
                metadata=doc.metadata
            )
            langchain_docs.append(langchain_doc)
        
        # Create index with local embeddings
        print("🧠 Creating index with local embeddings...")
        print("   (This will download a small model on first run)")
        
        vector_store = VectorStore(use_local_embeddings=True)
        success = vector_store.create_index(langchain_docs)
        
        if success:
            print("\n🎉 Success! Index rebuilt with local embeddings!")
            print("✅ No more OpenAI API costs for embeddings")
            print("💰 Your Perplexity credits are preserved for responses")
            print("\nNext steps:")
            print("1. Run: python app.py")
            print("2. Open: http://localhost:8501")
            print("3. Ask questions - embeddings are now FREE!")
            return 0
        else:
            print("\n❌ Failed to create index")
            return 1
            
    except Exception as e:
        logger.error(f"Error: {e}")
        print(f"\n❌ Error: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main())