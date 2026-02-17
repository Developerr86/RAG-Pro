"""Configuration utilities for loading environment variables."""
import os
from pathlib import Path
from dotenv import load_dotenv

def load_env_config():
    """Load configuration from .env file."""
    env_path = Path('.') / '.env'
    load_dotenv(env_path)
    
    config = {
        'OPENAI_API_BASE': os.getenv('OPENAI_API_BASE', 'https://api.openai.com/v1'),
        'OPENAI_API_KEY': os.getenv('OPENAI_API_KEY'),
        'MODEL_ID': os.getenv('MODEL_ID', 'gpt-4o-mini'),
    }
    
    if not config['OPENAI_API_KEY']:
        raise ValueError("OPENAI_API_KEY must be set in .env file")
    
    return config
