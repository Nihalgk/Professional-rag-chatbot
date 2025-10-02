# RAG Chatbot Project

A professional Retrieval-Augmented Generation (RAG) chatbot built with Python, LlamaIndex, FAISS, and LangChain.

## Project Overview

This RAG chatbot combines the power of large language models with external document retrieval to provide accurate, context-aware responses. The system indexes documents, retrieves relevant information based on user queries, and generates informed responses.

## Features

- 📚 Document ingestion and processing
- 🔍 Semantic search with FAISS vector database
- 🤖 RAG pipeline with LlamaIndex and LangChain
- 🌐 Web interface for easy interaction
- 📊 Modular and extensible architecture
- 🔧 Configuration management
- 📝 Comprehensive logging

## Project Structure

```
java-rag-chatbot/
├── .github/
│   └── copilot-instructions.md
├── src/
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py
│   ├── data_processing/
│   │   ├── __init__.py
│   │   ├── document_loader.py
│   │   └── text_processor.py
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── vector_store.py
│   │   └── retriever.py
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── llm_client.py
│   │   └── rag_pipeline.py
│   ├── ui/
│   │   ├── __init__.py
│   │   ├── streamlit_app.py
│   │   └── templates/
│   └── utils/
│       ├── __init__.py
│       ├── logger.py
│       └── helpers.py
├── data/
│   ├── raw/
│   │   └── README.md
│   ├── processed/
│   │   └── README.md
│   └── embeddings/
│       └── README.md
├── tests/
│   ├── __init__.py
│   ├── test_data_processing.py
│   ├── test_retrieval.py
│   └── test_generation.py
├── docs/
│   └── API.md
├── .env.example
├── .gitignore
├── requirements.txt
├── setup.py
├── app.py
└── README.md
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd java-rag-chatbot
```

2. Create a virtual environment:
```bash
python -m venv venv
venv\Scripts\activate  # On Windows
# source venv/bin/activate  # On Linux/Mac
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up environment variables:
```bash
copy .env.example .env
# Edit .env with your API keys and configuration
```

## Quick Start

1. Add your documents to the `data/raw/` directory
2. Run the application:
```bash
python app.py
```
3. Open your browser and navigate to the provided URL (typically http://localhost:8501)

## Configuration

Edit the `.env` file to configure:
- OpenAI API key
- Vector database settings
- Document processing parameters
- UI preferences

## Usage

### Document Processing
The system automatically processes documents in the `data/raw/` directory, creating embeddings and storing them in the vector database.

### Querying
Use the web interface to ask questions. The system will:
1. Retrieve relevant document chunks
2. Generate context-aware responses
3. Provide source references

## Development

### Running Tests
```bash
python -m pytest tests/
```

### Adding New Document Types
Extend the `DocumentLoader` class in `src/data_processing/document_loader.py`

### Customizing the RAG Pipeline
Modify `src/generation/rag_pipeline.py` to adjust retrieval and generation parameters

## Dependencies

- **LlamaIndex**: Document indexing and retrieval
- **FAISS**: Vector similarity search
- **LangChain**: LLM integration and chaining
- **Streamlit**: Web interface
- **OpenAI**: Language model API
- **PyPDF2**: PDF processing
- **python-dotenv**: Environment management

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support

For questions and support, please open an issue on the GitHub repository.