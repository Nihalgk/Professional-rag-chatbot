# RAG Chatbot API Documentation

This document provides detailed information about the RAG Chatbot API and its components.

## Table of Contents

1. [Configuration](#configuration)
2. [Data Processing](#data-processing)
3. [Retrieval System](#retrieval-system)
4. [Generation Components](#generation-components)
5. [Web Interface](#web-interface)
6. [Utilities](#utilities)

## Configuration

### Settings Module

The `src.config.settings` module handles all configuration management.

#### Environment Variables

| Variable | Description | Default | Required |
|----------|-------------|---------|----------|
| `OPENAI_API_KEY` | OpenAI API key | - | Yes |
| `OPENAI_MODEL` | GPT model to use | `gpt-3.5-turbo` | No |
| `EMBEDDING_MODEL` | Embedding model | `text-embedding-ada-002` | No |
| `CHUNK_SIZE` | Document chunk size | `1000` | No |
| `CHUNK_OVERLAP` | Chunk overlap size | `200` | No |
| `TOP_K_RESULTS` | Max retrieval results | `5` | No |
| `SIMILARITY_THRESHOLD` | Min similarity score | `0.7` | No |

#### Settings Class

```python
from src.config.settings import settings

# Access configuration
api_key = settings.OPENAI_API_KEY
chunk_size = settings.CHUNK_SIZE

# Validate environment
if settings.validate_environment():
    print("Configuration is valid")
```

## Data Processing

### Document Loader

The `DocumentLoader` class handles loading various document formats.

#### Supported Formats

- PDF (.pdf)
- Word Documents (.docx)
- Text Files (.txt)
- Markdown (.md)
- HTML (.html)
- CSV (.csv)
- Excel (.xlsx, .xls)
- JSON (.json)

#### Usage

```python
from src.data_processing.document_loader import DocumentLoader

loader = DocumentLoader()

# Load single document
document = loader.load_document("path/to/document.pdf")

# Load all documents from directory
documents = loader.load_documents("data/raw/")
```

#### Document Structure

```python
{
    "content": "Extracted text content",
    "metadata": {
        "source": "path/to/file.pdf",
        "filename": "file.pdf",
        "file_type": ".pdf",
        "file_size": 1024,
        "modified_time": 1640995200.0
    }
}
```

### Text Processor

The `TextProcessor` class handles text cleaning and chunking.

#### Usage

```python
from src.data_processing.text_processor import TextProcessor

processor = TextProcessor()

# Process documents into chunks
processed_docs = processor.process_documents(documents)

# Clean text
clean_text = processor.clean_text("  Messy   text  ")

# Extract key phrases
keywords = processor.extract_key_phrases(text, max_phrases=10)
```

#### Chunk Structure

```python
Document(
    page_content="Chunk text content",
    metadata={
        "source": "path/to/file.pdf",
        "filename": "file.pdf",
        "chunk_id": 0,
        "total_chunks": 5,
        "chunk_tokens": 245,
        "chunk_chars": 987
    }
)
```

## Retrieval System

### Vector Store

The `VectorStore` class manages FAISS vector database operations.

#### Usage

```python
from src.retrieval.vector_store import VectorStore

vector_store = VectorStore()

# Create index from documents
success = vector_store.create_index(processed_documents)

# Load existing index
success = vector_store.load_index()

# Perform similarity search
results = vector_store.similarity_search("query", k=5)

# Get index statistics
stats = vector_store.get_index_stats()
```

### Document Retriever

The `DocumentRetriever` class provides high-level retrieval operations.

#### Usage

```python
from src.retrieval.retriever import DocumentRetriever

retriever = DocumentRetriever()

# Initialize retriever
success = retriever.initialize()

# Retrieve relevant documents
documents = retriever.retrieve_documents("machine learning", max_results=5)

# Get context for query
context = retriever.get_context_for_query("deep learning", max_context_length=4000)

# Get source information
sources = retriever.get_sources_for_query("neural networks")
```

#### Retrieved Document Structure

```python
{
    "rank": 1,
    "content": "Document chunk content",
    "similarity_score": 0.85,
    "relevance_score": 0.92,
    "metadata": {
        "filename": "document.pdf",
        "chunk_id": 2,
        "source": "/path/to/document.pdf"
    }
}
```

## Generation Components

### LLM Client

The `LLMClient` class handles OpenAI API interactions.

#### Usage

```python
from src.generation.llm_client import LLMClient

llm_client = LLMClient()

# Generate basic response
messages = [{"role": "user", "content": "Hello"}]
response = llm_client.generate_response(messages)

# Generate RAG response
rag_response = llm_client.generate_rag_response(
    query="What is AI?",
    context="Artificial Intelligence is..."
)

# Summarize text
summary = llm_client.summarize_text(long_text, max_length=200)
```

#### Response Structure

```python
{
    "content": "Generated response text",
    "model": "gpt-3.5-turbo",
    "usage": {
        "prompt_tokens": 50,
        "completion_tokens": 30,
        "total_tokens": 80
    },
    "finish_reason": "stop",
    "temperature": 0.7,
    "max_tokens": 1000
}
```

### RAG Pipeline

The `RAGPipeline` class orchestrates the complete RAG process.

#### Usage

```python
from src.generation.rag_pipeline import RAGPipeline

pipeline = RAGPipeline()

# Initialize pipeline
success = pipeline.initialize()

# Process query
response = pipeline.process_query(
    "What are the benefits of machine learning?",
    include_sources=True
)

# Get conversation history
history = pipeline.get_conversation_history()

# Clear conversation
pipeline.clear_conversation_history()
```

#### Pipeline Response Structure

```python
{
    "answer": "Generated answer based on retrieved context",
    "sources": [
        {
            "filename": "ml_guide.pdf",
            "similarity_score": 0.89,
            "chunk_id": 3
        }
    ],
    "query": "Original user query",
    "metadata": {
        "retrieval_time": 0.234,
        "generation_time": 1.567,
        "total_time": 1.801,
        "context_length": 2048,
        "documents_found": 3,
        "tokens_used": 150
    }
}
```

## Web Interface

### Streamlit Application

The web interface is built with Streamlit and provides:

- Interactive chat interface
- Document upload and management
- System monitoring and statistics
- Configuration management

#### Running the Application

```bash
# Using the main entry point
python app.py

# Or directly with Streamlit
streamlit run src/ui/streamlit_app.py
```

#### Features

- **Chat Interface**: Interactive conversation with the RAG system
- **Document Management**: Upload and organize documents
- **Source Attribution**: View sources for each response
- **System Statistics**: Monitor performance and status
- **Response Metadata**: Detailed information about each query

## Utilities

### Logger

Centralized logging configuration.

```python
from src.utils.logger import setup_logger, get_logger

# Set up main logger
logger = setup_logger("my_app")

# Get module-specific logger
module_logger = get_logger("my_module")

# Log messages
logger.info("Application started")
logger.error("An error occurred")
```

### Helpers

Various utility functions.

```python
from src.utils.helpers import (
    sanitize_filename,
    format_file_size,
    format_duration,
    extract_keywords
)

# Sanitize filename
clean_name = sanitize_filename("my file!@#.txt")

# Format file size
size_str = format_file_size(1024 * 1024)  # "1.0 MB"

# Format duration
duration_str = format_duration(125.7)  # "2m 5.7s"

# Extract keywords
keywords = extract_keywords(text, max_keywords=5)
```

## Error Handling

### Common Exceptions

- **Configuration Errors**: Missing API keys or invalid settings
- **Document Processing Errors**: Unsupported file formats or corrupted files
- **Retrieval Errors**: Vector index not found or corrupted
- **Generation Errors**: API rate limits or invalid requests
- **File System Errors**: Permission issues or disk space

### Error Response Format

```python
{
    "error": "Error description",
    "error_type": "ConfigurationError",
    "timestamp": "2024-01-01T12:00:00Z",
    "context": {
        "component": "vector_store",
        "operation": "load_index"
    }
}
```

## Performance Considerations

### Optimization Tips

1. **Chunking**: Adjust chunk size based on document type
2. **Caching**: Enable embedding caching for repeated documents
3. **Batch Processing**: Process multiple documents together
4. **Memory Management**: Monitor memory usage with large corpora
5. **API Limits**: Implement rate limiting for OpenAI API calls

### Scaling Guidelines

- **Small Scale** (< 1000 docs): Default settings work well
- **Medium Scale** (1000-10000 docs): Consider GPU acceleration for FAISS
- **Large Scale** (> 10000 docs): Implement distributed processing

## Security

### Best Practices

1. **API Keys**: Store securely in environment variables
2. **File Validation**: Validate uploaded files before processing
3. **Input Sanitization**: Clean user inputs before processing
4. **Access Control**: Implement proper authentication if deployed
5. **Data Privacy**: Handle sensitive documents appropriately

## Troubleshooting

### Common Issues

1. **"System not initialized"**: Run `pipeline.initialize()` first
2. **"No documents found"**: Check document directory and file formats
3. **"API key validation failed"**: Verify OpenAI API key is correct
4. **"Index not found"**: Build vector index using document processing
5. **"Out of memory"**: Reduce chunk size or batch size

### Debug Mode

Enable debug logging for detailed troubleshooting:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## Contributing

See the main README.md for contribution guidelines and development setup instructions.