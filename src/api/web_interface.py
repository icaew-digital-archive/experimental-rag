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
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi import Request
import asyncio
import hashlib
import hmac
import time
from urllib.parse import parse_qs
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

# Open CORS only when there is no sign-in: with a session cookie, letting any
# website call the API would let other sites act as a signed-in visitor
if not os.getenv("SITE_PASSWORD"):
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


# Password-only sign-in, switched on by setting SITE_PASSWORD (e.g. on the server).
# Without it the app is open, as when run locally.
SITE_PASSWORD = os.getenv("SITE_PASSWORD", "")
SESSION_COOKIE = "archive_session"
SESSION_DAYS = 30
OPEN_PATHS = {"/login", "/health"}
STATIC_DIR = Path(__file__).parent / "static"


def _session_key() -> bytes:
    # Derived from the password, so changing the password signs everyone out
    return hashlib.sha256(("archive-session:" + SITE_PASSWORD).encode()).digest()


def make_session() -> str:
    expires = str(int(time.time()) + SESSION_DAYS * 86400)
    sig = hmac.new(_session_key(), expires.encode(), hashlib.sha256).hexdigest()
    return f"{expires}.{sig}"


def valid_session(value: str) -> bool:
    try:
        expires, sig = value.split(".", 1)
        good = hmac.new(_session_key(), expires.encode(), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, good) and int(expires) > time.time()
    except Exception:
        return False


@app.middleware("http")
async def require_password(request: Request, call_next):
    if not SITE_PASSWORD or request.url.path in OPEN_PATHS:
        return await call_next(request)
    if valid_session(request.cookies.get(SESSION_COOKIE, "")):
        return await call_next(request)
    if request.method == "GET" and "text/html" in request.headers.get("accept", ""):
        return RedirectResponse("/login", status_code=303)
    return JSONResponse({"detail": "Sign in required"}, status_code=401)


def login_page(error: str = "") -> HTMLResponse:
    html = (STATIC_DIR / "login.html").read_text(encoding="utf-8")
    if error:
        html = html.replace("<!--ERROR-->", f'<p class="error">{error}</p>')
    return HTMLResponse(html, status_code=401 if error else 200)


@app.get("/login", response_class=HTMLResponse)
async def login_form():
    return login_page()


@app.post("/login")
async def login(request: Request):
    form = parse_qs((await request.body()).decode("utf-8", "replace"))
    password = (form.get("password") or [""])[0]
    if not SITE_PASSWORD or not hmac.compare_digest(password.encode(), SITE_PASSWORD.encode()):
        await asyncio.sleep(1.5)  # slow down guessing
        return login_page("That password isn't right.")
    response = RedirectResponse("/", status_code=303)
    https = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    response.set_cookie(SESSION_COOKIE, make_session(), max_age=SESSION_DAYS * 86400,
                        httponly=True, secure=https, samesite="lax")
    return response


@app.get("/logout")
async def logout():
    response = RedirectResponse("/login", status_code=303)
    response.delete_cookie(SESSION_COOKIE)
    return response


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
