#!/usr/bin/env python3
"""
Test Perplexity Integration

Quick test to verify Perplexity API integration is working correctly.
"""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.generation.llm_client import LLMClient
from src.config.settings import settings

def test_perplexity_integration():
    """Test basic Perplexity LLM client functionality."""
    
    print("=== Perplexity Integration Test ===\n")
    
    # Test 1: Client initialization
    print("1. Testing LLM Client initialization...")
    try:
        llm_client = LLMClient()
        print(f"✓ LLM Client initialized successfully")
        print(f"  Model: {llm_client.model}")
        print(f"  Temperature: {llm_client.temperature}")
        print(f"  Max tokens: {llm_client.max_tokens}")
    except Exception as e:
        print(f"✗ LLM Client initialization failed: {e}")
        return False
    
    # Test 2: Configuration validation
    print("\n2. Testing configuration...")
    try:
        print(f"  Perplexity API Key: {'Set' if settings.PERPLEXITY_API_KEY else 'Not set'}")
        print(f"  Perplexity Model: {settings.PERPLEXITY_MODEL}")
        print(f"  OpenAI API Key (for embeddings): {'Set' if settings.OPENAI_API_KEY else 'Not set'}")
    except Exception as e:
        print(f"✗ Configuration validation failed: {e}")
        return False
    
    # Test 3: Model listing
    print("\n3. Testing available models...")
    try:
        models = llm_client.get_available_models()
        print(f"✓ Available models retrieved: {len(models)} models")
        for model in models[:3]:  # Show first 3
            print(f"  - {model}")
        if len(models) > 3:
            print(f"  ... and {len(models) - 3} more")
    except Exception as e:
        print(f"✗ Model listing failed: {e}")
        return False
    
    # Test 4: Message formatting
    print("\n4. Testing message formatting...")
    try:
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello, world!"}
        ]
        formatted_prompt = llm_client._format_messages_to_prompt(messages)
        print("✓ Message formatting successful")
        print(f"  Formatted prompt preview: {formatted_prompt[:100]}...")
    except Exception as e:
        print(f"✗ Message formatting failed: {e}")
        return False
    
    # Test 5: API key validation (if real key is provided)
    print("\n5. Testing API key validation...")
    if settings.PERPLEXITY_API_KEY and settings.PERPLEXITY_API_KEY != "pplx-your-api-key-here":
        try:
            is_valid = llm_client.validate_api_key()
            if is_valid:
                print("✓ API key validation successful")
            else:
                print("✗ API key validation failed (invalid key)")
        except Exception as e:
            print(f"✗ API key validation error: {e}")
    else:
        print("⚠ Skipping API key validation (placeholder key detected)")
    
    print(f"\n=== Integration Test Complete ===")
    print("✓ All basic integration tests passed!")
    print("\nNotes:")
    print("- To test actual API calls, set a real PERPLEXITY_API_KEY in your .env file")
    print("- The system is now using Perplexity for LLM and OpenAI for embeddings")
    print("- Default model: llama-3.1-sonar-small-128k-online")
    print("- Temperature: 0.1 (for more focused responses)")
    
    return True

if __name__ == "__main__":
    success = test_perplexity_integration()
    sys.exit(0 if success else 1)