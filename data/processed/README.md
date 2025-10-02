# Processed Documents

This directory contains documents that have been processed and chunked for the RAG system.

## Contents

- **Text chunks** - Documents split into manageable pieces
- **Metadata** - Information about each chunk (source, position, etc.)
- **Processing logs** - Details about the processing pipeline

## Processing Pipeline

1. **Document Loading** - Raw documents are loaded and parsed
2. **Text Extraction** - Text content is extracted from various formats
3. **Cleaning** - Text is normalized and cleaned
4. **Chunking** - Long documents are split into smaller, overlapping chunks
5. **Metadata Enrichment** - Additional information is added to each chunk

## Chunk Properties

- **Size**: Configurable (default: 1000 characters)
- **Overlap**: Configurable (default: 200 characters)
- **Metadata**: Source file, chunk position, token count, etc.

## File Structure

Processed documents are typically stored as JSON files with the following structure:

```json
{
  "chunks": [
    {
      "content": "Text content of the chunk...",
      "metadata": {
        "source": "path/to/original/file.pdf",
        "chunk_id": 0,
        "total_chunks": 5,
        "chunk_tokens": 245,
        "chunk_chars": 987
      }
    }
  ],
  "processing_info": {
    "processed_at": "2024-01-01T12:00:00Z",
    "total_chunks": 5,
    "total_tokens": 1234
  }
}
```

## Automatic Processing

- Files are automatically processed when added to the raw directory
- Processing occurs during index building/rebuilding
- Results are cached to avoid reprocessing unchanged files