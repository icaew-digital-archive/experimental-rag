# Digital Archive RAG System

**⚠️ Experimental Repository** - Bare bones functional RAG system for Preservica assets.

Simple RAG system that queries archived documents from Preservica using semantic search and OpenAI.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Create `.env` file with your credentials:
   ```env
   USERNAME=your_preservica_username
   PASSWORD=your_preservica_password
   TENANT=your_preservica_tenant
   SERVER=https://your-preservica-server.com
   OPENAI_API_KEY=your_openai_api_key
   ```

## CLI Commands

### Download Assets from Preservica
```bash
# Download single asset
python src/enhanced_preservica_downloader.py --asset <asset_id> <download_folder>

# Download multiple assets from file
python src/enhanced_preservica_downloader.py --assets-file <file.txt> <download_folder>

# Download folder
python src/enhanced_preservica_downloader.py --folder <folder_id> <download_folder>

# Options
--use-asset-ref          # Use asset reference in filename
--original-only          # Download original files only
--metadata-only          # Download metadata only
```

### Ingest Documents
```bash
# Ingest PDFs
python src/cli.py ingest-pdfs <pdf_directory>

# Ingest metadata (one of these required)
python src/cli.py ingest-metadata --asset-refs <asset1> <asset2> <asset3>
python src/cli.py ingest-metadata --asset-file <asset_list.txt>
```

### Query
```bash
# Basic query
python src/cli.py query "your question here"

# Options
--n-results <number>     # Number of results (default: 5)
--search-only            # Search only, no AI response
--source-filter <type>   # Filter by 'pdf' or 'metadata'

# Interactive mode
python src/cli.py interactive

# System stats
python src/cli.py stats
```

### Web Interface
```bash
python src/api/web_interface.py
# Then visit http://localhost:8000
```

## Tech Stack

- **Vector DB**: ChromaDB
- **Embeddings**: OpenAI (`text-embedding-3-small`) or SentenceTransformers (`all-MiniLM-L6-v2`)
- **LLM**: OpenAI GPT-3.5-turbo
- **Framework**: LangChain
- **PDF Processing**: PyMuPDF, pdfminer, PyPDF2
- **Web**: FastAPI + Uvicorn
- **Preservica**: pyPreservica

## What It Does

- Downloads PDFs and metadata from Preservica
- Extracts text from PDFs
- Stores embeddings in ChromaDB vector database
- Searches documents semantically
- Generates responses using OpenAI GPT

## Status

Experimental - minimal functional implementation. Use at your own risk.
