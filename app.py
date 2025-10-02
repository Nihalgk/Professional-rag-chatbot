#!/usr/bin/env python3
"""
RAG Chatbot Main Application Entry Point

This is the main entry point for the RAG chatbot application.
It initializes the system and launches the Streamlit web interface.
"""

import os
import sys
import subprocess
from pathlib import Path

# Add src directory to Python path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

from src.utils.logger import setup_logger
from src.config.settings import Settings

def main():
    """Main application entry point."""
    # Setup logging
    logger = setup_logger()
    logger.info("Starting RAG Chatbot Application")
    
    try:
        # Load configuration
        settings = Settings()
        logger.info("Configuration loaded successfully")
        
        # Validate environment
        if not settings.validate_environment():
            logger.error("Environment validation failed. Please check your .env file.")
            return 1
        
        # Create necessary directories
        os.makedirs("data/raw", exist_ok=True)
        os.makedirs("data/processed", exist_ok=True)
        os.makedirs("data/embeddings", exist_ok=True)
        logger.info("Data directories created/verified")
        
        # Launch Streamlit app
        streamlit_app_path = src_path / "ui" / "streamlit_app.py"
        
        logger.info("Launching Streamlit web interface...")
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            str(streamlit_app_path),
            "--server.address", "localhost",
            "--server.port", str(settings.UI_PORT),
            "--server.headless", "false"
        ])
        
    except KeyboardInterrupt:
        logger.info("Application stopped by user")
        return 0
    except Exception as e:
        logger.error(f"Application error: {str(e)}")
        return 1

if __name__ == "__main__":
    exit(main())