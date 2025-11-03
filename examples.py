"""
Example usage scripts for the RAG system
"""
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from rag_system.rag_core import RAGSystem
from enhanced_preservica_downloader import EnhancedPreservicaDownloader
from utils import extract_asset_refs_from_filenames, create_asset_list_file
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def example_download_and_ingest():
    """Example: Download assets and ingest into RAG system"""
    print("Example: Download and Ingest Workflow")
    print("=" * 40)
    
    # Initialize downloader
    downloader = EnhancedPreservicaDownloader()
    
    # Example asset references (replace with actual ones)
    asset_refs = [
        "bb45f999-7c07-4471-9c30-54b057c500ff",
        "cc56e888-8d18-5582-0d41-65c168d611ee"
    ]
    
    download_folder = Path("./data/pdfs")
    download_folder.mkdir(parents=True, exist_ok=True)
    
    # Download assets with metadata
    print("Downloading assets...")
    results = downloader.batch_download_with_metadata(
        asset_refs, download_folder, use_asset_ref=True, original_only=True
    )
    
    print(f"Download complete: {results['successful_downloads']}/{results['total_assets']} assets")
    
    # Initialize RAG system
    print("Setting up RAG system...")
    rag_system = RAGSystem()
    rag_system.setup_vector_store()
    
    # Ingest PDFs
    print("Ingesting PDFs...")
    pdf_stats = rag_system.ingest_pdfs(download_folder)
    print(f"PDF ingestion: {pdf_stats['successful_pdfs']}/{pdf_stats['total_pdfs']} PDFs")
    
    # Ingest metadata
    print("Ingesting metadata...")
    metadata_stats = rag_system.ingest_metadata(asset_refs)
    print(f"Metadata ingestion: {metadata_stats['successful_assets']}/{metadata_stats['total_assets']} assets")
    
    print("Ingestion complete!")

def example_query_workflow():
    """Example: Query the RAG system"""
    print("Example: Query Workflow")
    print("=" * 30)
    
    # Initialize RAG system
    rag_system = RAGSystem()
    rag_system.setup_vector_store()
    
    # Example queries
    queries = [
        "What documents discuss financial regulations?",
        "Find information about audit procedures",
        "Show me documents related to compliance"
    ]
    
    for query in queries:
        print(f"\nQuery: {query}")
        print("-" * 50)
        
        result = rag_system.query(query, n_results=3)
        
        if result.get('response'):
            print(f"Response: {result['response']}")
        
        if result.get('preservica_links'):
            print("\nRelated Documents:")
            for link in result['preservica_links']:
                print(f"  • {link['title']}: {link['url']}")
        
        print(f"\nFound {result['total_search_results']} relevant documents")

def example_batch_processing():
    """Example: Process a large number of assets"""
    print("Example: Batch Processing")
    print("=" * 30)
    
    # Create asset list file
    asset_refs = [
        "asset1-ref-here",
        "asset2-ref-here", 
        "asset3-ref-here"
    ]
    
    asset_list_file = Path("./asset_list.txt")
    create_asset_list_file(asset_refs, asset_list_file)
    
    # Download using file
    downloader = EnhancedPreservicaDownloader()
    download_folder = Path("./data/pdfs")
    
    print("Batch downloading from file...")
    results = downloader.batch_download_with_metadata(
        asset_refs, download_folder, use_asset_ref=True
    )
    
    print(f"Batch download results:")
    print(f"  Total: {results['total_assets']}")
    print(f"  Successful: {results['successful_downloads']}")
    print(f"  Failed: {len(results['failed_assets'])}")
    
    # Extract asset refs from downloaded files
    extracted_refs = extract_asset_refs_from_filenames(download_folder)
    print(f"Extracted {len(extracted_refs)} asset references from filenames")

def example_system_stats():
    """Example: Get system statistics"""
    print("Example: System Statistics")
    print("=" * 30)
    
    rag_system = RAGSystem()
    rag_system.setup_vector_store()
    
    stats = rag_system.get_system_stats()
    
    print("Vector Store Stats:")
    print(f"  Total documents: {stats['vector_store'].get('total_documents', 0)}")
    print(f"  Collection: {stats['vector_store'].get('collection_name', 'N/A')}")
    print(f"  Embedding model: {stats['vector_store'].get('embedding_model', 'N/A')}")
    
    print(f"\nLLM available: {stats['llm_available']}")
    
    print("\nConfiguration:")
    for key, value in stats['config'].items():
        print(f"  {key}: {value}")

if __name__ == "__main__":
    print("RAG System Examples")
    print("=" * 20)
    print("Choose an example to run:")
    print("1. Download and Ingest")
    print("2. Query Workflow") 
    print("3. Batch Processing")
    print("4. System Statistics")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice == "1":
        example_download_and_ingest()
    elif choice == "2":
        example_query_workflow()
    elif choice == "3":
        example_batch_processing()
    elif choice == "4":
        example_system_stats()
    else:
        print("Invalid choice")

