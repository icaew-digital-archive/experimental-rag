"""
Enhanced Preservica Asset Downloader
Integrates with the RAG system for metadata extraction
"""
import argparse
import os
import logging
from pathlib import Path
from typing import List, Dict, Any
import json
from datetime import datetime

from dotenv import load_dotenv
from pyPreservica import *
from pyPreservica import only_assets
from metadata_processor.metadata_extractor import MetadataProcessor

# Load configuration
load_dotenv(override=True)

class EnhancedPreservicaDownloader:
    """Enhanced downloader that also extracts metadata for RAG system"""
    
    def __init__(self):
        self.username = os.getenv('PRESERVICA_USERNAME') or os.getenv('USERNAME')
        self.password = os.getenv('PRESERVICA_PASSWORD') or os.getenv('PASSWORD')
        self.tenant = os.getenv('PRESERVICA_TENANT') or os.getenv('TENANT')
        self.server = os.getenv('PRESERVICA_SERVER') or os.getenv('SERVER')
        
        # Initialize Preservica client
        self.client = EntityAPI(
            username=self.username,
            password=self.password,
            tenant=self.tenant,
            server=self.server
        )
        
        # Initialize metadata processor
        self.metadata_processor = MetadataProcessor()
        
        # Setup logging
        self.setup_logging()
    
    def setup_logging(self):
        """Setup logging configuration"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s [%(levelname)s] %(message)s',
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler('preservica_download.log')
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def download_asset_with_metadata(self, asset_ref: str, download_folder: Path, 
                                   use_asset_ref: bool = False, original_only: bool = False) -> Dict[str, Any]:
        """Download asset and extract metadata for RAG system"""
        self.logger.info(f"Processing asset: {asset_ref}")
        
        result = {
            'asset_ref': asset_ref,
            'download_success': False,
            'metadata_success': False,
            'downloaded_files': [],
            'metadata': {},
            'error': None
        }
        
        try:
            # Download the asset
            download_success = self._download_asset(asset_ref, download_folder, use_asset_ref, original_only)
            result['download_success'] = download_success
            
            if download_success:
                # Get list of downloaded files
                result['downloaded_files'] = self._get_downloaded_files(asset_ref, download_folder, use_asset_ref)
            
            # Extract metadata
            metadata = self.metadata_processor.extract_asset_metadata(asset_ref)
            if metadata and 'error' not in metadata:
                result['metadata'] = metadata
                result['metadata_success'] = True
                
                # Save metadata to JSON file
                metadata_file = download_folder / f"{asset_ref}_metadata.json"
                self.metadata_processor.save_metadata(metadata, metadata_file)
            
        except Exception as e:
            result['error'] = str(e)
            self.logger.error(f"Error processing asset {asset_ref}: {e}")
        
        return result
    
    def _download_asset(self, asset_ref: str, download_folder: Path, 
                       use_asset_ref: bool, original_only: bool) -> bool:
        """Download a single asset (adapted from original script)"""
        error_count = 0
        try:
            asset = self.client.asset(asset_ref)
            for representation in self.client.representations(asset):
                # If original_only, only process Preservation representations
                if original_only:
                    rep_name = (getattr(representation, 'name', '') or '').lower()
                    rep_type = (getattr(representation, 'type', '') or '').lower()
                    if not rep_name and not rep_type:
                        self.logger.warning(f"Representation has no name or type; treating as preservation for --original-only.")
                    elif 'preservation' not in rep_name and 'preservation' not in rep_type:
                        self.logger.info(f"Skipping representation (not preservation): name='{rep_name}', type='{rep_type}'")
                        continue
                
                for content_object in self.client.content_objects(representation):
                    generations = list(self.client.generations(content_object))
                    # If original_only is True, only process the first generation
                    if original_only and generations:
                        generations = [generations[0]]
                        self.logger.info(f"Downloading only original generation for asset {asset_ref}")
                    
                    for generation in generations:
                        for bitstream in generation.bitstreams:
                            download_path = self._get_download_path(download_folder, bitstream, asset_ref, use_asset_ref)
                            
                            if not download_path.exists():
                                self.logger.info(f'Downloading {download_path.name} ({asset_ref})')
                                try:
                                    self.client.bitstream_content(bitstream, download_path)
                                except Exception as e:
                                    self.logger.error(f"Error downloading {bitstream.filename}: {e}")
                                    error_count += 1
            
            return error_count == 0
            
        except Exception as e:
            self.logger.error(f"Error processing asset {asset_ref}: {e}")
            return False
    
    def _get_download_path(self, download_folder: Path, bitstream, asset_ref: str, use_asset_ref: bool) -> Path:
        """Determine the download path for a bitstream"""
        if use_asset_ref:
            ext = Path(bitstream.filename).suffix
            new_filename = f"{asset_ref}{ext}"
            return download_folder / new_filename
        else:
            return download_folder / bitstream.filename
    
    def _get_downloaded_files(self, asset_ref: str, download_folder: Path, use_asset_ref: bool) -> List[str]:
        """Get list of downloaded files for an asset"""
        files = []
        if use_asset_ref:
            # Look for files starting with asset_ref
            pattern = f"{asset_ref}.*"
            files = [str(f) for f in download_folder.glob(pattern)]
        else:
            # This is more complex without knowing original filenames
            # For now, return all files in the directory
            files = [str(f) for f in download_folder.glob("*") if f.is_file()]
        
        return files
    
    def batch_download_with_metadata(self, asset_refs: List[str], download_folder: Path,
                                   use_asset_ref: bool = False, original_only: bool = False) -> Dict[str, Any]:
        """Download multiple assets with metadata extraction"""
        self.logger.info(f"Starting batch download of {len(asset_refs)} assets")
        
        results = {
            'total_assets': len(asset_refs),
            'successful_downloads': 0,
            'successful_metadata': 0,
            'failed_assets': [],
            'asset_results': []
        }
        
        for i, asset_ref in enumerate(asset_refs, 1):
            self.logger.info(f"Processing asset {i}/{len(asset_refs)}: {asset_ref}")
            
            result = self.download_asset_with_metadata(asset_ref, download_folder, use_asset_ref, original_only)
            results['asset_results'].append(result)
            
            if result['download_success']:
                results['successful_downloads'] += 1
            
            if result['metadata_success']:
                results['successful_metadata'] += 1
            
            if result['error']:
                results['failed_assets'].append({
                    'asset_ref': asset_ref,
                    'error': result['error']
                })
        
        # Save batch results
        results_file = download_folder / f"batch_download_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        self.logger.info(f"Batch download complete. Results saved to {results_file}")
        return results
    
    def batch_download_from_folder(self, folder_ref: str, download_folder: Path,
                                 use_asset_ref: bool = False, original_only: bool = False) -> Dict[str, Any]:
        """Download all assets from a folder with metadata extraction"""
        self.logger.info(f"Starting folder download from {folder_ref}")
        
        # Get all assets in the folder
        try:
            # Deal with special root case
            if folder_ref == 'root':
                folder_ref = None
            
            # Get all assets in the folder
            assets = list(filter(only_assets, self.client.all_descendants(folder_ref)))
            asset_refs = [asset.reference for asset in assets]
            
            self.logger.info(f"Found {len(asset_refs)} assets in folder")
            
            # Use the existing batch download method
            return self.batch_download_with_metadata(asset_refs, download_folder, use_asset_ref, original_only)
            
        except Exception as e:
            self.logger.error(f"Error processing folder {folder_ref}: {e}")
            return {
                'total_assets': 0,
                'successful_downloads': 0,
                'successful_metadata': 0,
                'failed_assets': [{'folder_ref': folder_ref, 'error': str(e)}],
                'asset_results': []
            }

def main():
    """Main function for enhanced downloader"""
    parser = argparse.ArgumentParser(
        description="Enhanced Preservica Asset Downloader with RAG Integration",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument("download_folder", help="Directory where downloaded assets will be saved")
    
    # Download source options
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--asset', help='Single Preservica asset ID to download')
    group.add_argument('--assets-file', help='Path to a text file containing Preservica asset IDs (one per line)')
    group.add_argument('--folder', help='Single Preservica folder ID to download from. Use "root" for the root folder')
    
    # Optional arguments
    parser.add_argument('--use-asset-ref', action='store_true',
                       help='Use asset reference numbers in filenames instead of original filenames')
    parser.add_argument('--original-only', action='store_true',
                       help='Download only the original (first generation) files from each asset')
    parser.add_argument('--metadata-only', action='store_true',
                       help='Only extract metadata, do not download files')
    
    args = parser.parse_args()
    
    # Create download directory
    download_path = Path(args.download_folder)
    download_path.mkdir(parents=True, exist_ok=True)
    
    # Initialize downloader
    downloader = EnhancedPreservicaDownloader()
    
    try:
        if args.asset:
            # Single asset download
            result = downloader.download_asset_with_metadata(
                args.asset, download_path, args.use_asset_ref, args.original_only
            )
            
            print(f"\nAsset Processing Complete:")
            print(f"  Asset: {result['asset_ref']}")
            print(f"  Download success: {result['download_success']}")
            print(f"  Metadata success: {result['metadata_success']}")
            print(f"  Files downloaded: {len(result['downloaded_files'])}")
            if result['error']:
                print(f"  Error: {result['error']}")
        
        elif args.assets_file:
            # Batch download
            with open(args.assets_file, 'r') as f:
                asset_refs = [line.strip() for line in f if line.strip()]
            
            results = downloader.batch_download_with_metadata(
                asset_refs, download_path, args.use_asset_ref, args.original_only
            )
            
            print(f"\nBatch Download Complete:")
            print(f"  Total assets: {results['total_assets']}")
            print(f"  Successful downloads: {results['successful_downloads']}")
            print(f"  Successful metadata: {results['successful_metadata']}")
            print(f"  Failed assets: {len(results['failed_assets'])}")
        
        elif args.folder:
            # Folder download
            print(f"Downloading from folder: {args.folder}")
            results = downloader.batch_download_from_folder(
                args.folder, download_path, args.use_asset_ref, args.original_only
            )
            
            print(f"\nFolder Download Complete:")
            print(f"  Total assets: {results['total_assets']}")
            print(f"  Successful downloads: {results['successful_downloads']}")
            print(f"  Successful metadata: {results['successful_metadata']}")
            print(f"  Failed assets: {len(results['failed_assets'])}")
    
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
