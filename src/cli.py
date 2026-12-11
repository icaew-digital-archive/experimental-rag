"""
Command Line Interface for RAG System
"""
import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

from rag_system.rag_core import RAGSystem
from config import Config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

def setup_rag_system() -> RAGSystem:
    """Initialize and setup the RAG system"""
    try:
        rag_system = RAGSystem()
        rag_system.setup_vector_store()
        logger.info("RAG system initialized successfully")
        return rag_system
    except Exception as e:
        logger.error(f"Failed to initialize RAG system: {e}")
        sys.exit(1)

def ingest_pdfs_command(args):
    """Handle PDF ingestion command"""
    rag_system = setup_rag_system()
    pdf_directory = Path(args.pdf_directory)
    
    if not pdf_directory.exists():
        logger.error(f"PDF directory does not exist: {pdf_directory}")
        sys.exit(1)
    
    logger.info(f"Ingesting PDFs from {pdf_directory}")
    stats = rag_system.ingest_pdfs(pdf_directory)
    
    print(f"\nPDF Ingestion Complete:")
    print(f"  Total PDFs processed: {stats['total_pdfs']}")
    print(f"  Successful PDFs: {stats['successful_pdfs']}")
    print(f"  Total chunks created: {stats['total_chunks']}")
    print(f"  Documents added to vector store: {stats['documents_added']}")

def ingest_metadata_command(args):
    """Handle metadata ingestion command"""
    rag_system = setup_rag_system()
    
    if args.asset_file:
        # Read asset references from file
        with open(args.asset_file, 'r') as f:
            asset_refs = [line.strip() for line in f if line.strip()]
    else:
        asset_refs = args.asset_refs
    
    logger.info(f"Ingesting metadata for {len(asset_refs)} assets")
    stats = rag_system.ingest_metadata(asset_refs)
    
    print(f"\nMetadata Ingestion Complete:")
    print(f"  Total assets processed: {stats['total_assets']}")
    print(f"  Successful assets: {stats['successful_assets']}")
    print(f"  Documents added to vector store: {stats['documents_added']}")

def query_command(args):
    """Handle query command"""
    rag_system = setup_rag_system()
    
    logger.info(f"Querying: {args.query}")
    result = rag_system.query(
        query=args.query,
        n_results=args.n_results,
        generate_response=not args.search_only,
        source_filter=args.source_filter
    )
    
    print(f"\nQuery: {result['query']}")
    print("=" * 50)
    
    if result.get('response'):
        print(f"\nAI Response:")
        print(result['response'])
    
    if result.get('preservica_links'):
        print(f"\nRelated Documents:")
        for link in result['preservica_links']:
            print(f"  • {link['title']}: {link['url']}")
    
    if result.get('search_results'):
        print(f"\nSearch Results ({result['total_search_results']} found):")
        for i, search_result in enumerate(result['search_results'], 1):
            metadata = search_result['metadata']
            print(f"\n{i}. Source: {metadata.get('source', 'unknown')}")
            if metadata.get('file_name'):
                print(f"   File: {metadata['file_name']}")
            if metadata.get('title'):
                print(f"   Title: {metadata['title']}")
            print(f"   Content: {search_result['document'][:200]}...")
    
    if result.get('context_used'):
        print(f"\nContext used: {result['context_used']} documents")
    if result.get('model_used'):
        print(f"Model used: {result['model_used']}")

def stats_command(args):
    """Handle stats command"""
    rag_system = setup_rag_system()
    stats = rag_system.get_system_stats()
    
    print("\nSystem Statistics:")
    print("=" * 30)
    print(f"Vector Store:")
    print(f"  Total documents: {stats['vector_store'].get('total_documents', 0)}")
    print(f"  Collection name: {stats['vector_store'].get('collection_name', 'N/A')}")
    print(f"  Embedding model: {stats['vector_store'].get('embedding_model', 'N/A')}")
    print(f"LLM available: {stats['llm_available']}")
    print(f"Configuration:")
    for key, value in stats['config'].items():
        print(f"  {key}: {value}")

def interactive_command(args):
    """Handle interactive command"""
    rag_system = setup_rag_system()
    
    print("\nInteractive RAG System")
    print("=" * 30)
    print("Type 'quit' or 'exit' to stop")
    print("Type 'stats' to see system statistics")
    print("Type 'help' for more commands")
    print()
    
    while True:
        try:
            query = input("Query: ").strip()
            
            if query.lower() in ['quit', 'exit']:
                break
            elif query.lower() == 'stats':
                stats = rag_system.get_system_stats()
                print(f"Total documents: {stats['vector_store'].get('total_documents', 0)}")
                print(f"LLM available: {stats['llm_available']}")
                continue
            elif query.lower() == 'help':
                print("Available commands:")
                print("  quit/exit - Exit the program")
                print("  stats - Show system statistics")
                print("  help - Show this help")
                continue
            elif not query:
                continue
            
            result = rag_system.query(query, n_results=3)
            
            if result.get('response'):
                print(f"\nResponse: {result['response']}")
            
            if result.get('preservica_links'):
                print(f"\nRelated Documents:")
                for link in result['preservica_links']:
                    print(f"  • {link['title']}: {link['url']}")
            
            print()
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")
    
    print("\nGoodbye!")

def build_catalogue_command(args):
    """Build or refresh the metadata index of public assets from Preservica's search index"""
    rag_system = setup_rag_system()
    exclude = set(args.exclude_folders) if args.exclude_folders else None
    stats = rag_system.catalogue.build(exclude) if exclude else rag_system.catalogue.build()
    print(f"\nMetadata index up to date:")
    print(f"  Public assets in the main area: {stats['assets']:,}")
    print(f"  New or changed entries embedded: {stats['embedded']:,}")
    print(f"  Removed (no longer public or deleted): {stats['removed']:,}")
    print(f"  Records in the metadata index: {stats['total']:,}")

def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description="Digital Archive RAG System CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # PDF ingestion command
    pdf_parser = subparsers.add_parser('ingest-pdfs', help='Ingest PDF files')
    pdf_parser.add_argument('pdf_directory', help='Directory containing PDF files')
    pdf_parser.set_defaults(func=ingest_pdfs_command)
    
    # Metadata ingestion command
    metadata_parser = subparsers.add_parser('ingest-metadata', help='Ingest metadata from Preservica')
    metadata_group = metadata_parser.add_mutually_exclusive_group(required=True)
    metadata_group.add_argument('--asset-refs', nargs='+', help='Asset references to ingest')
    metadata_group.add_argument('--asset-file', help='File containing asset references (one per line)')
    metadata_parser.set_defaults(func=ingest_metadata_command)
    
    # Catalogue command
    catalogue_parser = subparsers.add_parser(
        'build-metadata', help="Build or refresh the metadata index of public assets from Preservica's search index")
    catalogue_parser.add_argument('--exclude-folders', nargs='+',
                                  help='Folder references to leave out (default: the Admin area)')
    catalogue_parser.set_defaults(func=build_catalogue_command)
    
    # Query command
    query_parser = subparsers.add_parser('query', help='Query the archive')
    query_parser.add_argument('query', help='Query string')
    query_parser.add_argument('--n-results', type=int, default=5, help='Number of results to return')
    query_parser.add_argument('--search-only', action='store_true', help='Only search, do not generate response')
    query_parser.add_argument('--source-filter', choices=['pdf', 'metadata'], help='Filter by source type')
    query_parser.set_defaults(func=query_command)
    
    # Stats command
    stats_parser = subparsers.add_parser('stats', help='Show system statistics')
    stats_parser.set_defaults(func=stats_command)
    
    # Interactive command
    interactive_parser = subparsers.add_parser('interactive', help='Start interactive mode')
    interactive_parser.set_defaults(func=interactive_command)
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    try:
        args.func(args)
    except Exception as e:
        logger.error(f"Command failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

