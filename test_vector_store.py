#!/usr/bin/env python3
"""
Test Vector Store Loading

Quick test to verify the vector store can load the index correctly.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.retrieval.vector_store import VectorStore
from src.utils.logger import setup_logger

def test_vector_store():
    """Test vector store loading"""
    
    logger = setup_logger()
    print("🔍 Testing Vector Store Loading")
    print("=" * 50)
    
    try:
        # Initialize vector store
        print("1. Initializing vector store...")
        vector_store = VectorStore()
        
        # Try to load index
        print("2. Loading vector index...")
        success = vector_store.load_index()
        
        if success:
            print("✅ Vector index loaded successfully!")
            
            # Test a simple query
            print("3. Testing similarity search...")
            results = vector_store.similarity_search("remote work", k=2)
            
            if results:
                print(f"✅ Found {len(results)} relevant documents")
                for i, result in enumerate(results, 1):
                    print(f"   {i}. {result.page_content[:100]}...")
            else:
                print("⚠️  No results found for test query")
                
            return True
        else:
            print("❌ Failed to load vector index")
            return False
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    success = test_vector_store()
    if success:
        print("\n🎉 Vector store is working correctly!")
        print("Your RAG chatbot should be functional at http://localhost:8501")
    else:
        print("\n❌ Vector store has issues. Check the logs above.")