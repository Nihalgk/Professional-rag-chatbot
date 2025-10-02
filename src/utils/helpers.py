"""
Helper Utilities Module

Contains various utility functions used throughout the RAG chatbot application.
"""

import os
import hashlib
import json
from typing import Any, Dict, List, Optional, Union
from pathlib import Path
import time
from datetime import datetime, timedelta
import re

def sanitize_filename(filename: str) -> str:
    """
    Sanitize a filename by removing or replacing invalid characters.
    
    Args:
        filename (str): Original filename
        
    Returns:
        str: Sanitized filename
    """
    # Remove or replace invalid characters
    sanitized = re.sub(r'[<>:"/\\|?*]', '_', filename)
    
    # Remove multiple underscores
    sanitized = re.sub(r'_+', '_', sanitized)
    
    # Remove leading/trailing dots and spaces
    sanitized = sanitized.strip('. ')
    
    # Ensure filename is not empty
    if not sanitized:
        sanitized = "unnamed_file"
    
    return sanitized

def calculate_file_hash(file_path: Union[str, Path]) -> str:
    """
    Calculate MD5 hash of a file.
    
    Args:
        file_path (Union[str, Path]): Path to the file
        
    Returns:
        str: MD5 hash of the file
    """
    hash_md5 = hashlib.md5()
    
    try:
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    except Exception:
        return ""

def format_file_size(size_bytes: int) -> str:
    """
    Format file size in human-readable format.
    
    Args:
        size_bytes (int): Size in bytes
        
    Returns:
        str: Formatted size string
    """
    if size_bytes == 0:
        return "0 B"
    
    size_names = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    
    while size_bytes >= 1024 and i < len(size_names) - 1:
        size_bytes /= 1024.0
        i += 1
    
    return f"{size_bytes:.1f} {size_names[i]}"

def format_duration(seconds: float) -> str:
    """
    Format duration in human-readable format.
    
    Args:
        seconds (float): Duration in seconds
        
    Returns:
        str: Formatted duration string
    """
    if seconds < 1:
        return f"{seconds*1000:.0f}ms"
    elif seconds < 60:
        return f"{seconds:.1f}s"
    else:
        minutes = int(seconds // 60)
        remaining_seconds = seconds % 60
        return f"{minutes}m {remaining_seconds:.1f}s"

def truncate_text(text: str, max_length: int = 100, suffix: str = "...") -> str:
    """
    Truncate text to a maximum length.
    
    Args:
        text (str): Text to truncate
        max_length (int): Maximum length
        suffix (str): Suffix to add when truncating
        
    Returns:
        str: Truncated text
    """
    if len(text) <= max_length:
        return text
    
    return text[:max_length - len(suffix)] + suffix

def clean_text_for_display(text: str) -> str:
    """
    Clean text for display purposes.
    
    Args:
        text (str): Text to clean
        
    Returns:
        str: Cleaned text
    """
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove control characters
    text = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', text)
    
    return text.strip()

def extract_keywords(text: str, max_keywords: int = 10) -> List[str]:
    """
    Extract keywords from text (simple implementation).
    
    Args:
        text (str): Text to extract keywords from
        max_keywords (int): Maximum number of keywords
        
    Returns:
        List[str]: List of keywords
    """
    # Simple keyword extraction
    words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
    
    # Common stop words to exclude
    stop_words = {
        'the', 'and', 'or', 'but', 'for', 'nor', 'yet', 'so', 'a', 'an',
        'this', 'that', 'these', 'those', 'is', 'are', 'was', 'were',
        'been', 'have', 'has', 'had', 'will', 'would', 'could', 'should',
        'may', 'might', 'must', 'can', 'do', 'does', 'did', 'get', 'got',
        'make', 'made', 'take', 'took', 'come', 'came', 'go', 'went',
        'see', 'saw', 'know', 'knew', 'think', 'thought', 'say', 'said',
        'tell', 'told', 'ask', 'asked', 'give', 'gave', 'find', 'found'
    }
    
    # Filter out stop words and count frequency
    word_freq = {}
    for word in words:
        if word not in stop_words and len(word) > 2:
            word_freq[word] = word_freq.get(word, 0) + 1
    
    # Sort by frequency and return top keywords
    sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
    return [word for word, freq in sorted_words[:max_keywords]]

def validate_json(json_string: str) -> bool:
    """
    Validate if a string is valid JSON.
    
    Args:
        json_string (str): JSON string to validate
        
    Returns:
        bool: True if valid JSON, False otherwise
    """
    try:
        json.loads(json_string)
        return True
    except (json.JSONDecodeError, TypeError):
        return False

def safe_json_loads(json_string: str, default: Any = None) -> Any:
    """
    Safely load JSON with a default value.
    
    Args:
        json_string (str): JSON string to load
        default (Any): Default value if loading fails
        
    Returns:
        Any: Loaded JSON data or default value
    """
    try:
        return json.loads(json_string)
    except (json.JSONDecodeError, TypeError):
        return default

def create_directories(*paths: Union[str, Path]) -> None:
    """
    Create directories if they don't exist.
    
    Args:
        *paths: Directory paths to create
    """
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)

def get_file_info(file_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Get comprehensive file information.
    
    Args:
        file_path (Union[str, Path]): Path to the file
        
    Returns:
        Dict[str, Any]: File information dictionary
    """
    file_path = Path(file_path)
    
    try:
        stat = file_path.stat()
        
        info = {
            'name': file_path.name,
            'stem': file_path.stem,
            'suffix': file_path.suffix,
            'size_bytes': stat.st_size,
            'size_formatted': format_file_size(stat.st_size),
            'modified_time': datetime.fromtimestamp(stat.st_mtime),
            'created_time': datetime.fromtimestamp(stat.st_ctime),
            'is_file': file_path.is_file(),
            'is_directory': file_path.is_dir(),
            'absolute_path': str(file_path.absolute()),
            'hash': calculate_file_hash(file_path) if file_path.is_file() else None
        }
        
        return info
        
    except Exception as e:
        return {
            'name': file_path.name,
            'error': str(e),
            'absolute_path': str(file_path.absolute())
        }

def batch_process(items: List[Any], batch_size: int = 100, delay: float = 0.0):
    """
    Process items in batches with optional delay.
    
    Args:
        items (List[Any]): Items to process
        batch_size (int): Size of each batch
        delay (float): Delay between batches in seconds
        
    Yields:
        List[Any]: Batch of items
    """
    for i in range(0, len(items), batch_size):
        batch = items[i:i + batch_size]
        yield batch
        
        if delay > 0 and i + batch_size < len(items):
            time.sleep(delay)

def retry_on_failure(func, max_retries: int = 3, delay: float = 1.0, backoff: float = 2.0):
    """
    Retry a function on failure with exponential backoff.
    
    Args:
        func: Function to retry
        max_retries (int): Maximum number of retries
        delay (float): Initial delay between retries
        backoff (float): Backoff multiplier
        
    Returns:
        Function result or raises last exception
    """
    def wrapper(*args, **kwargs):
        current_delay = delay
        last_exception = None
        
        for attempt in range(max_retries + 1):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_exception = e
                if attempt < max_retries:
                    time.sleep(current_delay)
                    current_delay *= backoff
                else:
                    raise last_exception
    
    return wrapper

def is_valid_url(url: str) -> bool:
    """
    Check if a string is a valid URL.
    
    Args:
        url (str): URL to validate
        
    Returns:
        bool: True if valid URL, False otherwise
    """
    url_pattern = re.compile(
        r'^https?://'  # http:// or https://
        r'(?:(?:[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?\.)+[A-Z]{2,6}\.?|'  # domain...
        r'localhost|'  # localhost...
        r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})'  # ...or ip
        r'(?::\d+)?'  # optional port
        r'(?:/?|[/?]\S+)$', re.IGNORECASE)
    
    return url_pattern.match(url) is not None