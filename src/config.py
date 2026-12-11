"""
RAG System Configuration
"""
import os
from pathlib import Path
from dotenv import load_dotenv, dotenv_values

# Load environment variables from the project's .env, whatever folder we're run from
_ENV_FILE = Path(__file__).parent.parent / ".env"
load_dotenv(_ENV_FILE)
# Read the file directly too: Linux sets its own USERNAME variable, which would
# otherwise take priority over the Preservica username in .env
_FILE = dotenv_values(_ENV_FILE)


def _setting(*names):
    for name in names:
        if _FILE.get(name):
            return _FILE[name]
    for name in names:
        if name != 'USERNAME' and os.getenv(name):
            return os.getenv(name)
    return None


class Config:
    # Preservica Configuration
    PRESERVICA_USERNAME = _setting('PRESERVICA_USERNAME', 'USERNAME')
    PRESERVICA_PASSWORD = _setting('PRESERVICA_PASSWORD', 'PASSWORD')
    PRESERVICA_TENANT = _setting('PRESERVICA_TENANT', 'TENANT')
    PRESERVICA_SERVER = _setting('PRESERVICA_SERVER', 'SERVER')
    
    # OpenAI Configuration
    OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
    
    # Directory Configuration
    BASE_DIR = Path(__file__).parent.parent
    PDF_STORAGE_DIR = BASE_DIR / "data" / "pdfs"
    METADATA_STORAGE_DIR = BASE_DIR / "data" / "metadata"
    CHROMA_PERSIST_DIR = BASE_DIR / "data" / "chroma_db"
    LOGS_DIR = BASE_DIR / "data" / "logs"
    
    # RAG Configuration
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    EMBEDDING_MODEL = "text-embedding-3-small"
    LLM_MODEL = "gpt-6.2-sol"
    
    # Create directories if they don't exist
    def __init__(self):
        for directory in [self.PDF_STORAGE_DIR, self.METADATA_STORAGE_DIR, 
                         self.CHROMA_PERSIST_DIR, self.LOGS_DIR]:
            directory.mkdir(parents=True, exist_ok=True)
