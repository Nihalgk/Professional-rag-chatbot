"""
Logging Configuration Module

Provides centralized logging setup for the RAG chatbot application.
"""

import logging
import sys
from pathlib import Path
from typing import Optional
import os
from datetime import datetime

from src.config.settings import settings

def setup_logger(
    name: Optional[str] = None,
    level: Optional[str] = None,
    log_file: Optional[str] = None
) -> logging.Logger:
    """
    Set up and configure logger for the application.
    
    Args:
        name (str, optional): Logger name. Defaults to root logger.
        level (str, optional): Log level. Defaults to settings.LOG_LEVEL.
        log_file (str, optional): Log file path. Defaults to settings.LOG_FILE.
    
    Returns:
        logging.Logger: Configured logger instance
    """
    # Get logger
    logger = logging.getLogger(name)
    
    # Set log level
    log_level = getattr(logging, (level or settings.LOG_LEVEL).upper(), logging.INFO)
    logger.setLevel(log_level)
    
    # Clear existing handlers to avoid duplicates
    logger.handlers.clear()
    
    # Create formatters
    detailed_formatter = logging.Formatter(
        fmt='%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    simple_formatter = logging.Formatter(
        fmt='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(simple_formatter)
    logger.addHandler(console_handler)
    
    # File handler
    log_file_path = log_file or settings.LOG_FILE
    try:
        # Create log directory if it doesn't exist
        log_path = Path(log_file_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file_path, encoding='utf-8')
        file_handler.setLevel(log_level)
        file_handler.setFormatter(detailed_formatter)
        logger.addHandler(file_handler)
        
    except Exception as e:
        logger.warning(f"Could not set up file logging: {e}")
    
    # Prevent propagation to avoid duplicate logs
    logger.propagate = False
    
    logger.info(f"Logger '{name or 'root'}' initialized with level {log_level}")
    return logger

def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance with the specified name.
    
    Args:
        name (str): Logger name
        
    Returns:
        logging.Logger: Logger instance
    """
    return logging.getLogger(name)

def log_function_call(func):
    """
    Decorator to log function calls and execution time.
    
    Args:
        func: Function to wrap
        
    Returns:
        Wrapped function
    """
    def wrapper(*args, **kwargs):
        logger = logging.getLogger(func.__module__)
        start_time = datetime.now()
        
        try:
            logger.debug(f"Calling {func.__name__} with args={args}, kwargs={kwargs}")
            result = func(*args, **kwargs)
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            logger.debug(f"{func.__name__} completed in {duration:.3f}s")
            return result
        except Exception as e:
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            logger.error(f"{func.__name__} failed after {duration:.3f}s: {str(e)}")
            raise
    
    return wrapper

def configure_third_party_loggers():
    """Configure logging for third-party libraries."""
    # Reduce verbosity of third-party loggers
    third_party_loggers = [
        'urllib3',
        'requests',
        'openai',
        'httpx',
        'faiss',
        'langchain',
        'streamlit'
    ]
    
    for logger_name in third_party_loggers:
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.WARNING)

def setup_application_logging():
    """Set up logging for the entire application."""
    # Configure third-party loggers first
    configure_third_party_loggers()
    
    # Set up main application logger
    main_logger = setup_logger("rag_chatbot")
    
    # Set up module-specific loggers
    module_loggers = [
        "src.config",
        "src.data_processing", 
        "src.retrieval",
        "src.generation",
        "src.ui",
        "src.utils"
    ]
    
    for module_name in module_loggers:
        setup_logger(module_name)
    
    main_logger.info("Application logging configured")
    return main_logger