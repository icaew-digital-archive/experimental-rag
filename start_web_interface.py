#!/usr/bin/env python3
"""
Startup script for the RAG web interface
"""
import sys
import os
from pathlib import Path

# Add the src directory to Python path
src_dir = Path(__file__).parent / "src"
sys.path.insert(0, str(src_dir))

# Change to src directory
os.chdir(src_dir)

# Now import and run the web interface
if __name__ == "__main__":
    import uvicorn
    from api.web_interface import app
    
    print("🚀 Starting RAG Web Interface...")
    print("📱 Access the interface at: http://localhost:8000")
    print("📚 API documentation at: http://localhost:8000/docs")
    print("🔍 Interactive queries at: http://localhost:8000/query")
    print("\nPress Ctrl+C to stop the server")
    
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)

