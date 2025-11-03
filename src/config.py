"""
RAG System Configuration
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    # Preservica Configuration
    PRESERVICA_USERNAME = os.getenv('PRESERVICA_USERNAME') or os.getenv('USERNAME')
    PRESERVICA_PASSWORD = os.getenv('PRESERVICA_PASSWORD') or os.getenv('PASSWORD')
    PRESERVICA_TENANT = os.getenv('PRESERVICA_TENANT') or os.getenv('TENANT')
    PRESERVICA_SERVER = os.getenv('PRESERVICA_SERVER') or os.getenv('SERVER')
    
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
    LLM_MODEL = "gpt-3.5-turbo"
    
    # Create directories if they don't exist
    def __init__(self):
        for directory in [self.PDF_STORAGE_DIR, self.METADATA_STORAGE_DIR, 
                         self.CHROMA_PERSIST_DIR, self.LOGS_DIR]:
            directory.mkdir(parents=True, exist_ok=True)
