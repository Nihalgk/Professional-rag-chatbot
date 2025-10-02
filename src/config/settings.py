"""
Configuration Settings for RAG Chatbot

This module handles all configuration settings including environment variables,
API keys, and system parameters.
"""

import os
from typing import Optional, List
from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # API Configuration
    PERPLEXITY_API_KEY: str = Field(..., env="PERPLEXITY_API_KEY")
    PERPLEXITY_MODEL: str = Field(default="llama-3.1-sonar-small-128k-online", env="PERPLEXITY_MODEL")
    OPENAI_API_KEY: str = Field(..., env="OPENAI_API_KEY")  # Still needed for embeddings
    EMBEDDING_MODEL: str = Field(default="text-embedding-ada-002", env="EMBEDDING_MODEL")
    
    # Vector Database Configuration
    VECTOR_DB_TYPE: str = Field(default="faiss", env="VECTOR_DB_TYPE")
    VECTOR_DB_PATH: str = Field(default="data/embeddings/faiss_index", env="VECTOR_DB_PATH")
    CHUNK_SIZE: int = Field(default=1000, env="CHUNK_SIZE")
    CHUNK_OVERLAP: int = Field(default=200, env="CHUNK_OVERLAP")
    
    # Retrieval Configuration
    TOP_K_RESULTS: int = Field(default=5, env="TOP_K_RESULTS")
    SIMILARITY_THRESHOLD: float = Field(default=0.7, env="SIMILARITY_THRESHOLD")
    
    # Generation Configuration
    MAX_TOKENS: int = Field(default=1000, env="MAX_TOKENS")
    TEMPERATURE: float = Field(default=0.1, env="TEMPERATURE")  # Lower temperature for factual responses
    
    # UI Configuration
    UI_PORT: int = Field(default=8501, env="UI_PORT")
    UI_TITLE: str = Field(default="RAG Chatbot", env="UI_TITLE")
    
    # Data Paths
    RAW_DATA_PATH: str = Field(default="data/raw", env="RAW_DATA_PATH")
    PROCESSED_DATA_PATH: str = Field(default="data/processed", env="PROCESSED_DATA_PATH")
    
    # Logging Configuration
    LOG_LEVEL: str = Field(default="INFO", env="LOG_LEVEL")
    LOG_FILE: str = Field(default="logs/app.log", env="LOG_FILE")
    
    # System Configuration
    MAX_FILE_SIZE_MB: int = Field(default=50, env="MAX_FILE_SIZE_MB")
    SUPPORTED_FILE_TYPES: List[str] = Field(
        default=[".pdf", ".txt", ".docx", ".md", ".html"],
        env="SUPPORTED_FILE_TYPES"
    )
    
    class Config:
        """Pydantic configuration."""
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
    
    def validate_environment(self) -> bool:
        """
        Validate that all required environment variables are set.
        
        Returns:
            bool: True if environment is valid, False otherwise
        """
        required_vars = ["PERPLEXITY_API_KEY", "OPENAI_API_KEY"]
        
        for var in required_vars:
            if not getattr(self, var, None):
                print(f"Error: Required environment variable {var} is not set")
                return False
        
        # Create necessary directories
        for path in [self.RAW_DATA_PATH, self.PROCESSED_DATA_PATH, "logs"]:
            Path(path).mkdir(parents=True, exist_ok=True)
        
        return True
    
    @property
    def vector_db_full_path(self) -> Path:
        """Get the full path to the vector database."""
        return Path(self.VECTOR_DB_PATH)
    
    @property
    def raw_data_full_path(self) -> Path:
        """Get the full path to raw data directory."""
        return Path(self.RAW_DATA_PATH)
    
    @property
    def processed_data_full_path(self) -> Path:
        """Get the full path to processed data directory."""
        return Path(self.PROCESSED_DATA_PATH)

# Global settings instance
settings = Settings()