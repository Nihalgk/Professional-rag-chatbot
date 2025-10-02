# Perplexity API Integration - Migration Summary

## Overview
Successfully migrated the RAG chatbot from OpenAI GPT models to Perplexity API while maintaining OpenAI for embeddings. The system now uses:
- **LLM**: Perplexity API with `llama-3.1-sonar-small-128k-online` model
- **Embeddings**: OpenAI `text-embedding-ada-002` (unchanged)
- **Temperature**: 0.1 (optimized for factual responses)

## Files Modified

### 1. Configuration Files
- **`requirements.txt`**: Added `llama-index-llms-perplexity>=0.1.0`
- **`.env.example`**: Updated with Perplexity configuration
- **`.env`**: Updated with actual Perplexity settings
- **`src/config/settings.py`**: Added Perplexity API key and model fields

### 2. Core LLM Integration
- **`src/generation/llm_client.py`**: Complete migration from OpenAI to Perplexity
  - Changed imports from `openai` to `llama_index.llms.perplexity`
  - Updated client initialization to use Perplexity LLM
  - Modified response generation to work with Perplexity API
  - Added message formatting helper for chat-to-prompt conversion
  - Updated validation and model listing methods

### 3. Updated Imports
- **`src/retrieval/vector_store.py`**: Fixed LangChain deprecation warnings
  - Updated to use `langchain_community` imports

### 4. User Interface
- **`src/ui/streamlit_app.py`**: Updated documentation to reflect new API requirements

### 5. Test Files
- **`tests/test_generation.py`**: Updated all test mocks to use Perplexity
  - Changed from OpenAI mocks to Perplexity mocks
  - Updated response structure expectations
  - Modified test assertions for new API format

## Key Changes Details

### API Configuration
```env
# New required environment variables
PERPLEXITY_API_KEY=pplx-your-api-key-here
PERPLEXITY_MODEL=llama-3.1-sonar-small-128k-online
TEMPERATURE=0.1

# Still required for embeddings
OPENAI_API_KEY=sk-your-api-key-here
```

### LLM Client Architecture
- **Before**: Direct OpenAI chat completion API calls
- **After**: LlamaIndex Perplexity LLM wrapper with completion API
- **Message Handling**: Added conversion from chat messages to single prompt format

### Response Structure
- **Before**: OpenAI chat completion response with choices and usage
- **After**: Perplexity completion response with text and token counts

## Available Models
The system now supports these Perplexity models:
- `llama-3.1-sonar-small-128k-online` (default)
- `llama-3.1-sonar-large-128k-online`
- `llama-3.1-sonar-huge-128k-online`
- `llama-3.1-8b-instruct`
- `llama-3.1-70b-instruct`

## Backward Compatibility
- All existing RAG pipeline functionality maintained
- Same API interfaces for document processing and retrieval
- OpenAI embeddings continue to work unchanged
- Vector database (FAISS) operations unaffected

## Testing Status
✅ **Integration Test**: All basic functionality verified
✅ **Import Tests**: All modules import successfully
✅ **Configuration**: Proper environment variable handling
✅ **Model Access**: Available models listing works
✅ **Message Formatting**: Chat-to-prompt conversion functional

## Usage Instructions
1. Set your Perplexity API key in `.env` file
2. Optionally adjust the model in `PERPLEXITY_MODEL` setting
3. Keep your OpenAI API key for embeddings
4. Run the application normally with `python app.py`

## Benefits of Migration
- **Better factual accuracy**: Perplexity models are optimized for factual responses
- **Online information**: Sonar models can access recent information
- **Cost optimization**: Potentially more cost-effective than OpenAI
- **Model variety**: Access to different Llama-based models
- **Lower temperature**: More focused and consistent responses (0.1 vs 0.7)

## Notes
- The RAG pipeline, document processing, and UI remain unchanged
- Vector embeddings continue using OpenAI for consistency
- All error handling and logging preserved
- Test suite updated to work with new mock structure