"""
Utility functions for the RAG system
"""
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
import json
import re

logger = logging.getLogger(__name__)

def extract_asset_refs_from_filenames(directory: Path) -> List[str]:
    """Extract asset references from downloaded filenames"""
    asset_refs = []
    
    for file_path in directory.glob("*"):
        if file_path.is_file():
            # Try to extract asset ref from filename
            # This assumes filenames are in format: asset_ref.pdf or asset_ref_metadata.json
            filename = file_path.stem
            
            # Remove common suffixes
            filename = re.sub(r'_metadata$', '', filename)
            filename = re.sub(r'_original$', '', filename)
            
            # Check if it looks like a UUID or asset reference
            if re.match(r'^[a-f0-9-]{36}$', filename) or len(filename) > 10:
                asset_refs.append(filename)
    
    return list(set(asset_refs))  # Remove duplicates

def create_asset_list_file(asset_refs: List[str], output_file: Path) -> None:
    """Create a text file with asset references, one per line"""
    with open(output_file, 'w') as f:
        for asset_ref in asset_refs:
            f.write(f"{asset_ref}\n")
    
    logger.info(f"Created asset list file: {output_file}")

def validate_preservica_credentials() -> bool:
    """Validate Preservica credentials"""
    try:
        from pyPreservica import EntityAPI
        from config import Config
        
        config = Config()
        client = EntityAPI(
            username=config.PRESERVICA_USERNAME,
            password=config.PRESERVICA_PASSWORD,
            tenant=config.PRESERVICA_TENANT,
            server=config.PRESERVICA_SERVER
        )
        
        # Try to access root folder
        client.folder("root")
        return True
        
    except Exception as e:
        logger.error(f"Preservica credentials validation failed: {e}")
        return False

def get_system_info() -> Dict[str, Any]:
    """Get comprehensive system information"""
    from config import Config
    import chromadb
    
    config = Config()
    info = {
        'directories': {
            'pdf_storage': str(config.PDF_STORAGE_DIR),
            'metadata_storage': str(config.METADATA_STORAGE_DIR),
            'chroma_persist': str(config.CHROMA_PERSIST_DIR),
            'logs': str(config.LOGS_DIR)
        },
        'configuration': {
            'chunk_size': config.CHUNK_SIZE,
            'chunk_overlap': config.CHUNK_OVERLAP,
            'embedding_model': config.EMBEDDING_MODEL,
            'llm_model': config.LLM_MODEL
        },
        'preservica_configured': bool(config.PRESERVICA_USERNAME),
        'openai_configured': bool(config.OPENAI_API_KEY)
    }
    
    # Check ChromaDB
    try:
        client = chromadb.PersistentClient(path=str(config.CHROMA_PERSIST_DIR))
        collections = client.list_collections()
        info['chromadb_collections'] = [col.name for col in collections]
    except Exception as e:
        info['chromadb_error'] = str(e)
    
    # Count files
    try:
        pdf_count = len(list(config.PDF_STORAGE_DIR.glob("*.pdf")))
        metadata_count = len(list(config.METADATA_STORAGE_DIR.glob("*.json")))
        info['file_counts'] = {
            'pdfs': pdf_count,
            'metadata_files': metadata_count
        }
    except Exception as e:
        info['file_count_error'] = str(e)
    
    return info

def cleanup_temp_files(directory: Path, extensions: List[str] = ['.tmp', '.temp']) -> int:
    """Clean up temporary files"""
    cleaned_count = 0
    
    for ext in extensions:
        for temp_file in directory.glob(f"*{ext}"):
            try:
                temp_file.unlink()
                cleaned_count += 1
                logger.info(f"Removed temporary file: {temp_file}")
            except Exception as e:
                logger.warning(f"Could not remove {temp_file}: {e}")
    
    return cleaned_count

def backup_metadata(metadata_dir: Path, backup_dir: Path) -> None:
    """Create a backup of metadata files"""
    backup_dir.mkdir(parents=True, exist_ok=True)
    
    metadata_files = list(metadata_dir.glob("*.json"))
    
    for metadata_file in metadata_files:
        backup_file = backup_dir / metadata_file.name
        try:
            import shutil
            shutil.copy2(metadata_file, backup_file)
            logger.info(f"Backed up: {metadata_file.name}")
        except Exception as e:
            logger.error(f"Failed to backup {metadata_file}: {e}")

def format_search_results(results: List[Dict[str, Any]], max_length: int = 200) -> str:
    """Format search results for display"""
    formatted = []
    
    for i, result in enumerate(results, 1):
        metadata = result.get('metadata', {})
        document = result.get('document', '')
        
        # Truncate document text
        if len(document) > max_length:
            document = document[:max_length] + "..."
        
        # Format source info
        source_info = f"Source {i}: {metadata.get('source', 'unknown')}"
        if metadata.get('file_name'):
            source_info += f" - {metadata['file_name']}"
        elif metadata.get('title'):
            source_info += f" - {metadata['title']}"
        
        formatted.append(f"{source_info}\n{document}")
    
    return "\n\n".join(formatted)

def validate_query(query: str) -> bool:
    """Validate user query"""
    if not query or not query.strip():
        return False
    
    # Check for minimum length
    if len(query.strip()) < 3:
        return False
    
    # Check for suspicious patterns (basic security)
    suspicious_patterns = ['<script', 'javascript:', 'data:', 'vbscript:']
    query_lower = query.lower()
    
    for pattern in suspicious_patterns:
        if pattern in query_lower:
            return False
    
    return True

