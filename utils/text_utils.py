"""Common utilities for document processing."""
import re
from typing import List
from pathlib import Path


def clean_text(text: str) -> str:
    """Clean and normalize text content."""
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s.,;:!?()-]', '', text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 100) -> List[str]:
    """Split text into overlapping chunks."""
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        
        # Try to end at a sentence boundary
        if end < len(text):
            last_period = chunk.rfind('.')
            if last_period > chunk_size * 0.5:  # Only if we have substantial content
                end = start + last_period + 1
                chunk = text[start:end]
        
        chunks.append(chunk.strip())
        start = end - overlap
    
    return chunks


def extract_text_from_markdown(file_path: str) -> str:
    """Extract text content from a markdown file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Remove markdown formatting
    content = re.sub(r'#{1,6}\s*', '', content)  # Headers
    content = re.sub(r'\*\*|__', '', content)    # Bold
    content = re.sub(r'\*|_', '', content)       # Italic
    content = re.sub(r'`{1,3}[^`]*`{1,3}', '', content)  # Code
    content = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', content)  # Links
    
    return clean_text(content)
