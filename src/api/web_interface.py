"""
FastAPI Web Interface for RAG System
"""
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
from fastapi import FastAPI, HTTPException, Query, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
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

# Pydantic models
class QueryRequest(BaseModel):
    query: str
    n_results: int = 5
    generate_response: bool = True
    source_filter: Optional[str] = None

class QueryResponse(BaseModel):
    query: str
    response: Optional[str] = None
    search_results: List[Dict[str, Any]]
    total_search_results: int
    context_used: Optional[int] = None
    preservica_links: Optional[List[Dict[str, str]]] = None
    model_used: Optional[str] = None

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
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Digital Archive RAG System</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; }
            .container { max-width: 800px; margin: 0 auto; }
            .query-form { margin: 20px 0; }
            .query-input { width: 100%; padding: 10px; font-size: 16px; }
            .submit-btn { padding: 10px 20px; font-size: 16px; background: #007bff; color: white; border: none; cursor: pointer; }
            .results { margin: 20px 0; }
            .result-item { border: 1px solid #ddd; padding: 15px; margin: 10px 0; border-radius: 5px; }
            .preservica-link { color: #007bff; text-decoration: none; }
            .preservica-link:hover { text-decoration: underline; }
            .stats { background: #f8f9fa; padding: 15px; border-radius: 5px; margin: 20px 0; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Digital Archive RAG System</h1>
            <p>Search and query your digital archive using natural language.</p>
            
            <div class="query-form">
                <form id="queryForm">
                    <input type="text" id="query" class="query-input" placeholder="Enter your question about the archive..." required>
                    <br><br>
                    <button type="submit" class="submit-btn">Search Archive</button>
                </form>
            </div>
            
            <div id="results" class="results"></div>
            <div id="stats" class="stats"></div>
        </div>
        
        <script>
            document.getElementById('queryForm').addEventListener('submit', async function(e) {
                e.preventDefault();
                console.log('Form submitted');
                
                const query = document.getElementById('query').value;
                const resultsDiv = document.getElementById('results');
                const statsDiv = document.getElementById('stats');
                
                console.log('Query:', query);
                resultsDiv.innerHTML = '<p>Searching...</p>';
                
                try {
                    console.log('Making API request...');
                    const response = await fetch('/query', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ query: query })
                    });
                    
                    console.log('Response status:', response.status);
                    const data = await response.json();
                    console.log('Response data:', data);
                    
                    let html = '<h2>Search Results</h2>';
                    
                    if (data.response) {
                        // Replace various link placeholders with actual Preservica links
                        let responseText = data.response;
                        if (data.search_results && data.search_results.length > 0) {
                            data.search_results.forEach((result, index) => {
                                const metadata = result.metadata || {};
                                const assetRef = metadata.asset_ref || metadata.file_name?.replace('.pdf', '') || '';
                                const title = metadata.title || metadata.file_name || 'Unknown Document';
                                const fileName = metadata.file_name || assetRef + '.pdf';
                                const preservicaUrl = 'https://icaew.access.preservica.com/portal/asset/sdb%3AIO%7C' + assetRef;
                                
                                // Replace various placeholder formats with actual links
                                const placeholders = [
                                    '(insert link)',
                                    '(Insert Preservica link here)',
                                    '(insert link here)',
                                    '(Insert link here)',
                                    '(provide the link to the specific document in Preservica)',
                                    '(provide link)',
                                    '(link)',
                                    '(insert link to Source ' + (index + 1) + ')',
                                    '(insert link to Source ' + (index + 1) + ')',
                                    '(link to Source ' + (index + 1) + ')',
                                    '[Source ' + (index + 1) + ': pdf - ' + fileName + ']',
                                    '[Source ' + (index + 1) + ': pdf - ' + assetRef + '.pdf]',
                                    '(Source ' + (index + 1) + ')',
                                    'Source ' + (index + 1)
                                ];
                                
                                const linkText = '<a href="' + preservicaUrl + '" target="_blank" style="color: #007bff; text-decoration: underline;">' + title + '</a>';
                                placeholders.forEach(placeholder => {
                                    responseText = responseText.replace(placeholder, linkText);
                                });
                            });
                        }
                        html += '<div class="result-item"><h3>AI Response:</h3><p>' + responseText + '</p></div>';
                    }
                
                // Add quality indicators if available
                if (data.quality_metrics) {
                    html += '<div class="result-item"><h3>Quality Indicators:</h3>';
                    
                    const contextQuality = data.quality_metrics.context_quality;
                    const responseValidation = data.quality_metrics.response_validation;
                    
                    html += '<div style="margin: 10px 0; padding: 10px; background: #f8f9fa; border-radius: 5px;">';
                    html += '<strong>Context Quality Score:</strong> ' + (contextQuality.relevance_score * 100).toFixed(1) + '%<br>';
                    html += '<strong>Response Confidence:</strong> ' + (responseValidation.confidence_score * 100).toFixed(1) + '%<br>';
                    
                    if (contextQuality.warnings && contextQuality.warnings.length > 0) {
                        html += '<div style="color: #856404; margin-top: 5px;"><strong>Context Warnings:</strong><ul>';
                        contextQuality.warnings.forEach(warning => {
                            html += '<li>' + warning + '</li>';
                        });
                        html += '</ul></div>';
                    }
                    
                    if (responseValidation.warnings && responseValidation.warnings.length > 0) {
                        html += '<div style="color: #856404; margin-top: 5px;"><strong>Response Warnings:</strong><ul>';
                        responseValidation.warnings.forEach(warning => {
                            html += '<li>' + warning + '</li>';
                        });
                        html += '</ul></div>';
                    }
                    
                    html += '</div></div>';
                }
                    
                    // Generate Related Documents from search results
                    if (data.search_results && data.search_results.length > 0) {
                        html += '<div class="result-item"><h3>Related Documents:</h3>';
                        data.search_results.forEach((result, index) => {
                            const metadata = result.metadata || {};
                            const assetRef = metadata.asset_ref || metadata.file_name?.replace('.pdf', '') || '';
                            const title = metadata.title || 'Untitled Document';
                            const description = metadata.description || '';
                            const fileName = metadata.file_name || 'Unknown Document';
                            const preservicaUrl = 'https://icaew.access.preservica.com/portal/asset/sdb%3AIO%7C' + assetRef;
                            
                            html += '<div style="margin: 15px 0; padding: 15px; border: 1px solid #e0e0e0; border-radius: 5px; background: #f9f9f9;">';
                            html += '<h4 style="margin: 0 0 8px 0; color: #333;"><a href="' + preservicaUrl + '" target="_blank" style="color: #007bff; text-decoration: none;">' + title + '</a></h4>';
                            if (description) {
                                html += '<p style="margin: 5px 0; color: #666; font-size: 14px;">' + description.substring(0, 200) + (description.length > 200 ? '...' : '') + '</p>';
                            }
                            html += '<small style="color: #888;">File: ' + fileName + '</small>';
                            html += '</div>';
                        });
                        html += '</div>';
                    }
                    
                    if (data.search_results && data.search_results.length > 0) {
                        html += '<div class="result-item"><h3>Relevant Content:</h3>';
                        data.search_results.forEach((result, index) => {
                            const metadata = result.metadata || {};
                            const assetRef = metadata.asset_ref || metadata.file_name?.replace('.pdf', '') || '';
                            const title = metadata.title || 'Untitled Document';
                            const fileName = metadata.file_name || 'Unknown Document';
                            const preservicaUrl = 'https://icaew.access.preservica.com/portal/asset/sdb%3AIO%7C' + assetRef;
                            
                            html += '<div style="margin: 10px 0; padding: 10px; background: #f8f9fa; border-radius: 3px;">';
                            html += '<strong>Source ' + (index + 1) + ':</strong> <a href="' + preservicaUrl + '" target="_blank" style="color: #007bff; text-decoration: underline;">' + title + '</a>';
                            html += '<br><small style="color: #666;">File: ' + fileName + '</small>';
                            html += '<br><small>' + result.document.substring(0, 200) + '...</small>';
                            html += '</div>';
                        });
                        html += '</div>';
                    }
                    
                    resultsDiv.innerHTML = html;
                    
                    // Update stats
                    statsDiv.innerHTML = '<h3>Query Statistics</h3><p>Results found: ' + data.total_search_results + 
                                       (data.context_used ? ' | Context used: ' + data.context_used : '') +
                                       (data.model_used ? ' | Model: ' + data.model_used : '') + '</p>';
                    
                } catch (error) {
                    console.error('Error:', error);
                    resultsDiv.innerHTML = '<p style="color: red;">Error: ' + error.message + '</p>';
                }
            });
            
            // Load system stats on page load
            fetch('/stats')
                .then(response => response.json())
                .then(data => {
                    const statsDiv = document.getElementById('stats');
                    statsDiv.innerHTML = '<h3>System Statistics</h3>' +
                                       '<p>Total documents: ' + (data.vector_store.total_documents || 0) + 
                                       ' | LLM available: ' + (data.llm_available ? 'Yes' : 'No') + '</p>';
                });
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.post("/query", response_model=QueryResponse)
async def query_archive(request: QueryRequest):
    """Query the archive using natural language"""
    try:
        result = rag_system.query(
            query=request.query,
            n_results=request.n_results,
            generate_response=request.generate_response,
            source_filter=request.source_filter
        )
        return QueryResponse(**result)
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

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
