"""
FastAPI Web Interface for RAG System
"""
import logging
import os
from typing import List, Dict, Any, Optional
from pathlib import Path
from fastapi import FastAPI, HTTPException, Query, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel
import uvicorn

from rag_system.rag_core import RAGSystem
from config import Config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Digital Archive RAG System",
    description="Retrieval-Augmented Generation system for digital archives",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG system
rag_system = None
config = Config()

# On a shared server, set RAG_READ_ONLY=1 so nobody can wipe or change the
# database from the web (the /ingest and /reset endpoints)
READ_ONLY = os.getenv("RAG_READ_ONLY", "").lower() in ("1", "true", "yes")


def refuse_if_read_only():
    if READ_ONLY:
        raise HTTPException(status_code=403, detail="This server is read-only")

# Pydantic models
class QueryRequest(BaseModel):
    query: str
    n_results: int = 5
    generate_response: bool = True
    source_filter: Optional[str] = None
    # "archive": search the metadata of public assets and read the best matches;
    # "documents": search only the documents already in the full-text collection
    mode: str = "archive"
    year_from: Optional[int] = None
    year_to: Optional[int] = None
    content_type: Optional[str] = None

class QueryResponse(BaseModel):
    query: str
    response: Optional[str] = None
    search_results: List[Dict[str, Any]]
    total_search_results: int
    context_used: Optional[int] = None
    preservica_links: Optional[List[Dict[str, str]]] = None
    model_used: Optional[str] = None
    response_html: Optional[str] = None
    cited_sources: Optional[List[Dict[str, Any]]] = None
    quality_metrics: Optional[Dict[str, Any]] = None
    full_text_refs: Optional[List[str]] = None
    read_now: Optional[List[str]] = None
    read_failed: Optional[List[str]] = None

class IngestRequest(BaseModel):
    pdf_directory: Optional[str] = None
    asset_refs: Optional[List[str]] = None

class IngestResponse(BaseModel):
    success: bool
    message: str
    stats: Optional[Dict[str, Any]] = None

class SystemStats(BaseModel):
    vector_store: Dict[str, Any]
    llm_available: bool
    metadata_records: int = 0
    config: Dict[str, Any]

# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize RAG system on startup"""
    global rag_system
    try:
        rag_system = RAGSystem()
        rag_system.setup_vector_store()
        logger.info("RAG system initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize RAG system: {e}")
        raise

# API Endpoints
@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main web interface"""
    html_content = (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(content=html_content)

@app.post("/query", response_model=QueryResponse)
async def query_archive(request: QueryRequest):
    """Query the archive using natural language"""
    try:
        if request.mode == "archive":
            result = await run_in_threadpool(
                rag_system.query_archive, request.query,
                year_from=request.year_from, year_to=request.year_to,
                content_type=request.content_type or None)
        else:
            result = await run_in_threadpool(
                rag_system.query, query=request.query, n_results=request.n_results,
                generate_response=request.generate_response, source_filter=request.source_filter)
        return QueryResponse(**result)
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/metadata/facets")
async def metadata_facets():
    """Content types and year range in the metadata, for the page's filters"""
    return await run_in_threadpool(rag_system.catalogue.facets)

@app.get("/search")
async def search_archive(
    q: str = Query(..., description="Search query"),
    n_results: int = Query(5, description="Number of results to return"),
    source_filter: Optional[str] = Query(None, description="Filter by source type (pdf/metadata)")
):
    """Simple search endpoint"""
    try:
        result = rag_system.search(q, n_results, source_filter)
        return result
    except Exception as e:
        logger.error(f"Search failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ingest", response_model=IngestResponse)
async def ingest_documents(request: IngestRequest):
    """Ingest documents into the system"""
    refuse_if_read_only()
    try:
        stats = {}
        
        if request.pdf_directory:
            pdf_path = Path(request.pdf_directory)
            if not pdf_path.exists():
                raise HTTPException(status_code=400, detail="PDF directory does not exist")
            
            pdf_stats = rag_system.ingest_pdfs(pdf_path)
            stats.update(pdf_stats)
        
        if request.asset_refs:
            metadata_stats = rag_system.ingest_metadata(request.asset_refs)
            stats.update(metadata_stats)
        
        if not request.pdf_directory and not request.asset_refs:
            raise HTTPException(status_code=400, detail="Must specify either pdf_directory or asset_refs")
        
        return IngestResponse(
            success=True,
            message="Documents ingested successfully",
            stats=stats
        )
        
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stats", response_model=SystemStats)
async def get_system_stats():
    """Get system statistics"""
    try:
        stats = rag_system.get_system_stats()
        return SystemStats(**stats)
    except Exception as e:
        logger.error(f"Failed to get stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/reset")
async def reset_vector_store():
    """Reset the vector store (delete all documents)"""
    refuse_if_read_only()
    try:
        rag_system.vector_store.reset_collection()
        return {"message": "Vector store reset successfully"}
    except Exception as e:
        logger.error(f"Reset failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "rag_system_initialized": rag_system is not None}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
