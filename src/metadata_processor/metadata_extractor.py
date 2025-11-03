"""
Metadata Processing Module
Handles bibliographic metadata extraction and processing
"""
import logging
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Any
from pyPreservica import EntityAPI
from config import Config

logger = logging.getLogger(__name__)

class MetadataProcessor:
    """Processes bibliographic metadata from Preservica assets"""
    
    def __init__(self):
        self.config = Config()
        self.client = None
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize Preservica client"""
        try:
            # Load environment variables with override to ensure we get the correct values
            from dotenv import load_dotenv
            load_dotenv(override=True)
            
            username = os.getenv('PRESERVICA_USERNAME', '').strip('"')
            password = os.getenv('PRESERVICA_PASSWORD', '').strip('"')
            tenant = os.getenv('PRESERVICA_TENANT', '')
            server = os.getenv('PRESERVICA_SERVER', '')
            
            logger.info(f"Connecting to Preservica with username: {username}")
            logger.info(f"Server: {server}, Tenant: {tenant}")
            
            self.client = EntityAPI(
                username=username,
                password=password,
                tenant=tenant,
                server=server
            )
            logger.info("Preservica client initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Preservica client: {e}")
            self.client = None
    
    def extract_asset_metadata(self, asset_ref: str) -> Dict[str, Any]:
        """Extract metadata from a Preservica asset"""
        if not self.client:
            logger.error("Preservica client not initialized")
            return {}
        
        try:
            asset = self.client.asset(asset_ref)
            
            metadata = {
                'asset_ref': asset_ref,
                'title': getattr(asset, 'title', ''),
                'description': getattr(asset, 'description', ''),
                'security_tag': getattr(asset, 'security_tag', ''),
                'parent_ref': getattr(asset, 'parent', ''),
                'created_date': getattr(asset, 'created_date', ''),
                'modified_date': getattr(asset, 'modified_date', ''),
                'custom_fields': {},
                'representations': [],
                'preservica_url': f"https://icaew.access.preservica.com/portal/asset/sdb%3AIO%7C{asset_ref}"
            }
            
            # Extract custom fields
            try:
                custom_fields = self.client.custom_fields(asset)
                for field in custom_fields:
                    metadata['custom_fields'][field.name] = field.value
            except Exception as e:
                logger.warning(f"Could not extract custom fields for {asset_ref}: {e}")
            
            # Extract representation information
            try:
                representations = list(self.client.representations(asset))
                for rep in representations:
                    rep_info = {
                        'name': getattr(rep, 'name', ''),
                        'type': getattr(rep, 'type', ''),
                        'ref': getattr(rep, 'reference', '')
                    }
                    metadata['representations'].append(rep_info)
            except Exception as e:
                logger.warning(f"Could not extract representations for {asset_ref}: {e}")
            
            return metadata
            
        except Exception as e:
            logger.error(f"Error extracting metadata for asset {asset_ref}: {e}")
            return {'asset_ref': asset_ref, 'error': str(e)}
    
    def create_searchable_metadata_text(self, metadata: Dict[str, Any]) -> str:
        """Create searchable text from metadata"""
        text_parts = []
        
        # Add basic fields
        if metadata.get('title'):
            text_parts.append(f"Title: {metadata['title']}")
        
        if metadata.get('description'):
            text_parts.append(f"Description: {metadata['description']}")
        
        # Add custom fields
        custom_fields = metadata.get('custom_fields', {})
        for field_name, field_value in custom_fields.items():
            if field_value:
                text_parts.append(f"{field_name}: {field_value}")
        
        # Add representation information
        representations = metadata.get('representations', [])
        if representations:
            rep_text = "Representations: " + ", ".join([
                f"{rep.get('name', 'Unknown')} ({rep.get('type', 'Unknown')})" 
                for rep in representations
            ])
            text_parts.append(rep_text)
        
        return " | ".join(text_parts)
    
    def save_metadata(self, metadata: Dict[str, Any], output_path: Path):
        """Save metadata to JSON file"""
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)
            logger.info(f"Metadata saved to {output_path}")
        except Exception as e:
            logger.error(f"Error saving metadata to {output_path}: {e}")
    
    def load_metadata(self, metadata_path: Path) -> Dict[str, Any]:
        """Load metadata from JSON file"""
        try:
            with open(metadata_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading metadata from {metadata_path}: {e}")
            return {}
    
    def batch_extract_metadata(self, asset_refs: List[str]) -> List[Dict[str, Any]]:
        """Extract metadata for multiple assets"""
        logger.info(f"Extracting metadata for {len(asset_refs)} assets")
        
        results = []
        for i, asset_ref in enumerate(asset_refs, 1):
            logger.info(f"Processing asset {i}/{len(asset_refs)}: {asset_ref}")
            try:
                metadata = self.extract_asset_metadata(asset_ref)
                results.append(metadata)
            except Exception as e:
                logger.error(f"Error processing asset {asset_ref}: {e}")
                results.append({'asset_ref': asset_ref, 'error': str(e)})
        
        return results
    
    def create_metadata_index(self, metadata_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Create an index of all metadata for quick lookup"""
        index = {
            'by_asset_ref': {},
            'by_title': {},
            'by_custom_field': {},
            'total_assets': len(metadata_list)
        }
        
        for metadata in metadata_list:
            asset_ref = metadata.get('asset_ref')
            if not asset_ref:
                continue
            
            # Index by asset reference
            index['by_asset_ref'][asset_ref] = metadata
            
            # Index by title
            title = metadata.get('title', '').lower()
            if title:
                if title not in index['by_title']:
                    index['by_title'][title] = []
                index['by_title'][title].append(asset_ref)
            
            # Index by custom fields
            custom_fields = metadata.get('custom_fields', {})
            for field_name, field_value in custom_fields.items():
                if field_value:
                    field_key = f"{field_name}:{field_value}".lower()
                    if field_key not in index['by_custom_field']:
                        index['by_custom_field'][field_key] = []
                    index['by_custom_field'][field_key].append(asset_ref)
        
        return index
