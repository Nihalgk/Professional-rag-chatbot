#!/usr/bin/env python3
"""
Test Specific Queries

Test the vector store with specific queries from our documents.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.retrieval.vector_store import VectorStore
from src.utils.logger import setup_logger

def test_queries():
    """Test vector store with specific queries"""
    
    logger = setup_logger()
    print("🔍 Testing Vector Store with Specific Queries")
    print("=" * 60)
    
    try:
        # Initialize vector store
        vector_store = VectorStore()
        
        # Load index
        success = vector_store.load_index()
        if not success:
            print("❌ Failed to load vector index")
            return False
        
        print("✅ Vector index loaded successfully!")
        print()
        
        # Test queries from our documents
        test_queries = [
            "office hours",
            "battery life",
            "employee handbook",
            "smartwatch",
            "vacation days",
            "warranty"
        ]
        
        for query in test_queries:
            print(f"🔍 Query: '{query}'")
            results = vector_store.similarity_search(query, k=2)
            
            if results:
                print(f"   ✅ Found {len(results)} results:")
                for i, (document, score) in enumerate(results, 1):
                    content_preview = document.page_content.replace('\n', ' ')[:80]
                    print(f"      {i}. [Score: {score:.3f}] {content_preview}...")
            else:
                print("   ⚠️  No results found")
            print()
            
        return True
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    success = test_queries()
    if success:
        print("🎉 Vector store testing complete!")
    else:
        print("❌ Vector store testing failed.")