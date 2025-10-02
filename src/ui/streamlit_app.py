"""
Streamlit Web Application for RAG Chatbot

A professional web interface for the RAG chatbot with conversation management,
document upload, and system monitoring capabilities.
"""

import streamlit as st
import os
import sys
import time
from pathlib import Path
from typing import List, Dict, Any
import json

# Add src to path for imports
src_path = Path(__file__).parent.parent
sys.path.insert(0, str(src_path))

from src.generation.rag_pipeline import RAGPipeline
from src.data_processing.document_loader import DocumentLoader
from src.data_processing.text_processor import TextProcessor
from src.retrieval.vector_store import VectorStore
from src.config.settings import settings
from src.utils.logger import setup_logger

# Initialize logger
logger = setup_logger()

# Page configuration
st.set_page_config(
    page_title=settings.UI_TITLE,
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        border-left: 4px solid #1f77b4;
    }
    .user-message {
        background-color: #f0f2f6;
        border-left-color: #ff6b6b;
    }
    .assistant-message {
        background-color: #e8f4fd;
        border-left-color: #1f77b4;
    }
    .source-box {
        background-color: #f8f9fa;
        padding: 0.5rem;
        border-radius: 0.25rem;
        margin: 0.25rem 0;
        border: 1px solid #dee2e6;
    }
    .metric-container {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def initialize_rag_pipeline():
    """Initialize and cache the RAG pipeline."""
    try:
        pipeline = RAGPipeline()
        if pipeline.initialize():
            logger.info("RAG pipeline initialized successfully in Streamlit")
            return pipeline
        else:
            logger.error("Failed to initialize RAG pipeline")
            return None
    except Exception as e:
        logger.error(f"Error initializing RAG pipeline: {str(e)}")
        return None

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<div class="main-header">🤖 RAG Chatbot</div>', unsafe_allow_html=True)
    
    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "rag_pipeline" not in st.session_state:
        st.session_state.rag_pipeline = None
    if "system_initialized" not in st.session_state:
        st.session_state.system_initialized = False
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Controls")
        
        # System Status
        st.subheader("System Status")
        if not st.session_state.system_initialized:
            if st.button("🚀 Initialize System", type="primary"):
                with st.spinner("Initializing RAG pipeline..."):
                    st.session_state.rag_pipeline = initialize_rag_pipeline()
                    st.session_state.system_initialized = st.session_state.rag_pipeline is not None
                    
                if st.session_state.system_initialized:
                    st.success("✅ System initialized successfully!")
                else:
                    st.error("❌ Failed to initialize system. Check logs.")
        else:
            st.success("✅ System ready")
            
            # Conversation controls
            st.subheader("Conversation")
            if st.button("🗑️ Clear Chat History"):
                st.session_state.messages = []
                if st.session_state.rag_pipeline:
                    st.session_state.rag_pipeline.clear_conversation_history()
                st.rerun()
            
            # Document management
            st.subheader("📚 Document Management")
            if st.button("📁 Manage Documents"):
                st.session_state.show_document_manager = True
            
            # System information
            if st.session_state.rag_pipeline:
                status = st.session_state.rag_pipeline.get_system_status()
                st.subheader("📊 System Info")
                st.write(f"**Conversations**: {status.get('conversation_length', 0)}")
                st.write(f"**Model**: {status.get('llm_model', 'Unknown')}")
                
                if st.button("📈 View Detailed Stats"):
                    st.session_state.show_stats = True
    
    # Main content area
    if not st.session_state.system_initialized:
        st.info("👋 Welcome! Please initialize the system using the sidebar to start chatting.")
        display_setup_instructions()
        return
    
    # Check if we should show document manager
    if st.session_state.get("show_document_manager", False):
        display_document_manager()
        return
    
    # Check if we should show stats
    if st.session_state.get("show_stats", False):
        display_system_stats()
        return
    
    # Chat interface
    display_chat_interface()

def display_chat_interface():
    """Display the main chat interface."""
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Show sources for assistant messages
            if message["role"] == "assistant" and "sources" in message:
                display_sources(message["sources"])
            
            # Show metadata for assistant messages
            if message["role"] == "assistant" and "metadata" in message:
                display_metadata(message["metadata"])
    
    # Chat input
    if prompt := st.chat_input("Ask me anything about your documents..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = st.session_state.rag_pipeline.process_query(prompt)
                
                # Display response
                st.markdown(response["answer"])
                
                # Display sources
                sources = response.get("sources", [])
                if sources:
                    display_sources(sources)
                
                # Display metadata
                metadata = response.get("metadata", {})
                if metadata:
                    display_metadata(metadata)
                
                # Add assistant message to chat history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response["answer"],
                    "sources": sources,
                    "metadata": metadata
                })

def display_sources(sources: List[Dict[str, Any]]):
    """Display source information."""
    if sources:
        st.subheader("📚 Sources")
        for i, source in enumerate(sources, 1):
            st.markdown(f"""
            <div class="source-box">
                <strong>{i}. {source.get('filename', 'Unknown')}</strong><br>
                <small>Similarity: {source.get('similarity_score', 0):.2f} | 
                Chunk: {source.get('chunk_id', 0)}</small>
            </div>
            """, unsafe_allow_html=True)

def display_metadata(metadata: Dict[str, Any]):
    """Display response metadata."""
    with st.expander("📊 Response Details", expanded=False):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Time", f"{metadata.get('total_time', 0):.3f}s")
        with col2:
            st.metric("Documents Found", metadata.get('documents_found', 0))
        with col3:
            st.metric("Tokens Used", metadata.get('tokens_used', 0))

def display_setup_instructions():
    """Display setup instructions for new users."""
    st.subheader("🚀 Getting Started")
    
    st.markdown("""
    **Welcome to the RAG Chatbot!** Here's how to get started:
    
    1. **Initialize the System**: Click the "Initialize System" button in the sidebar
    2. **Add Documents**: Upload your documents to the `data/raw/` folder
    3. **Build Index**: The system will automatically process your documents
    4. **Start Chatting**: Ask questions about your documents!
    
    ### Supported File Types
    - PDF (.pdf)
    - Word Documents (.docx)
    - Text Files (.txt)
    - Markdown (.md)
    - HTML (.html)
    - CSV (.csv)
    - Excel (.xlsx)
    - JSON (.json)
    
    ### Configuration
    Make sure to set up your `.env` file with your API keys:
    ```
    PERPLEXITY_API_KEY=your_perplexity_api_key_here
    OPENAI_API_KEY=your_openai_api_key_here  # For embeddings only
    ```
    """)

def display_document_manager():
    """Display the document management interface."""
    st.header("📚 Document Manager")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if st.button("← Back to Chat"):
            st.session_state.show_document_manager = False
            st.rerun()
    
    # Document upload
    st.subheader("📤 Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose files to upload",
        accept_multiple_files=True,
        type=['pdf', 'docx', 'txt', 'md', 'html', 'csv', 'xlsx', 'json']
    )
    
    if uploaded_files and st.button("Upload Files"):
        upload_documents(uploaded_files)
    
    # Current documents
    st.subheader("📁 Current Documents")
    display_current_documents()
    
    # Index management
    st.subheader("🔄 Index Management")
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🔄 Rebuild Index"):
            rebuild_index()
    
    with col2:
        if st.button("📊 Index Statistics"):
            display_index_stats()

def upload_documents(uploaded_files):
    """Handle document upload."""
    try:
        raw_data_path = Path(settings.RAW_DATA_PATH)
        raw_data_path.mkdir(parents=True, exist_ok=True)
        
        uploaded_count = 0
        for uploaded_file in uploaded_files:
            file_path = raw_data_path / uploaded_file.name
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            uploaded_count += 1
        
        st.success(f"✅ Uploaded {uploaded_count} files successfully!")
        
        # Rebuild index after upload
        if st.button("Process New Documents"):
            rebuild_index()
            
    except Exception as e:
        st.error(f"❌ Error uploading files: {str(e)}")

def display_current_documents():
    """Display current documents in the system."""
    try:
        raw_data_path = Path(settings.RAW_DATA_PATH)
        if not raw_data_path.exists():
            st.info("No documents folder found.")
            return
        
        files = list(raw_data_path.rglob("*"))
        files = [f for f in files if f.is_file()]
        
        if not files:
            st.info("No documents found. Upload some documents to get started!")
            return
        
        st.write(f"Found {len(files)} documents:")
        for file in files:
            file_size = file.stat().st_size / 1024  # KB
            st.write(f"- **{file.name}** ({file_size:.1f} KB)")
    
    except Exception as e:
        st.error(f"Error listing documents: {str(e)}")

def rebuild_index():
    """Rebuild the vector index."""
    try:
        with st.spinner("Rebuilding index..."):
            # Load documents
            loader = DocumentLoader()
            documents = loader.load_documents(settings.RAW_DATA_PATH)
            
            if not documents:
                st.error("No documents found to index!")
                return
            
            # Process documents
            processor = TextProcessor()
            processed_docs = processor.process_documents(documents)
            
            # Create vector store
            vector_store = VectorStore()
            success = vector_store.create_index(processed_docs)
            
            if success:
                st.success(f"✅ Index rebuilt successfully with {len(processed_docs)} chunks!")
                
                # Reinitialize pipeline
                st.session_state.rag_pipeline = initialize_rag_pipeline()
            else:
                st.error("❌ Failed to rebuild index!")
    
    except Exception as e:
        st.error(f"Error rebuilding index: {str(e)}")

def display_index_stats():
    """Display vector index statistics."""
    try:
        if st.session_state.rag_pipeline:
            stats = st.session_state.rag_pipeline.get_system_status()
            
            st.json(stats)
        else:
            st.error("System not initialized")
    
    except Exception as e:
        st.error(f"Error getting stats: {str(e)}")

def display_system_stats():
    """Display detailed system statistics."""
    st.header("📈 System Statistics")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if st.button("← Back to Chat"):
            st.session_state.show_stats = False
            st.rerun()
    
    if st.session_state.rag_pipeline:
        try:
            status = st.session_state.rag_pipeline.get_system_status()
            
            # System overview
            st.subheader("🖥️ System Overview")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("System Status", "✅ Running" if status['initialized'] else "❌ Not Ready")
            with col2:
                st.metric("Conversation Length", status.get('conversation_length', 0))
            with col3:
                st.metric("LLM Model", status.get('llm_model', 'Unknown'))
            
            # Detailed stats
            st.subheader("📊 Detailed Statistics")
            st.json(status)
            
        except Exception as e:
            st.error(f"Error displaying statistics: {str(e)}")
    else:
        st.error("System not initialized")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        st.error(f"Application error: {str(e)}")
        logger.error(f"Streamlit application error: {str(e)}")