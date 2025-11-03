"""
PDF Processing Module
Handles text extraction from PDF files
"""
import logging
from pathlib import Path
from typing import List, Dict, Optional
import PyPDF2
import fitz  # PyMuPDF
from pdfminer.high_level import extract_text as pdfminer_extract_text
from pdfminer.layout import LAParams

logger = logging.getLogger(__name__)

class PDFProcessor:
    """Processes PDF files to extract text content"""
    
    def __init__(self):
        self.supported_extensions = {'.pdf'}
    
    def extract_text_pypdf2(self, pdf_path: Path) -> str:
        """Extract text using PyPDF2"""
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
                return text.strip()
        except Exception as e:
            logger.error(f"PyPDF2 extraction failed for {pdf_path}: {e}")
            return ""
    
    def extract_text_pymupdf(self, pdf_path: Path) -> str:
        """Extract text using PyMuPDF"""
        try:
            doc = fitz.open(pdf_path)
            text = ""
            for page_num in range(doc.page_count):
                page = doc[page_num]
                text += page.get_text() + "\n"
            doc.close()
            return text.strip()
        except Exception as e:
            logger.error(f"PyMuPDF extraction failed for {pdf_path}: {e}")
            return ""
    
    def extract_text_pdfminer(self, pdf_path: Path) -> str:
        """Extract text using pdfminer"""
        try:
            laparams = LAParams(
                char_margin=2.0,
                line_margin=0.5,
                word_margin=0.1,
                boxes_flow=0.5,
                detect_vertical=False
            )
            text = pdfminer_extract_text(pdf_path, laparams=laparams)
            return text.strip()
        except Exception as e:
            logger.error(f"pdfminer extraction failed for {pdf_path}: {e}")
            return ""
    
    def extract_text(self, pdf_path: Path) -> str:
        """Extract text using multiple methods, returning the best result"""
        if not pdf_path.exists() or pdf_path.suffix.lower() != '.pdf':
            logger.warning(f"Invalid PDF file: {pdf_path}")
            return ""
        
        # Try different extraction methods
        methods = [
            ("PyMuPDF", self.extract_text_pymupdf),
            ("pdfminer", self.extract_text_pdfminer),
            ("PyPDF2", self.extract_text_pypdf2)
        ]
        
        best_text = ""
        best_length = 0
        
        for method_name, method_func in methods:
            try:
                text = method_func(pdf_path)
                if len(text) > best_length:
                    best_text = text
                    best_length = len(text)
                    logger.info(f"Best extraction method for {pdf_path.name}: {method_name}")
            except Exception as e:
                logger.warning(f"{method_name} failed for {pdf_path}: {e}")
        
        return best_text
    
    def chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """Split text into overlapping chunks"""
        if not text:
            return []
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            
            # Try to break at sentence boundary
            if end < len(text):
                # Look for sentence endings within the last 100 characters
                sentence_end = text.rfind('.', start, end)
                if sentence_end > start + chunk_size - 100:
                    end = sentence_end + 1
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            start = end - overlap
            if start >= len(text):
                break
        
        return chunks
    
    def process_pdf(self, pdf_path: Path, chunk_size: int = 1000, overlap: int = 200) -> Dict:
        """Process a PDF file and return extracted text and metadata"""
        logger.info(f"Processing PDF: {pdf_path}")
        
        # Extract text
        text = self.extract_text(pdf_path)
        
        if not text:
            logger.warning(f"No text extracted from {pdf_path}")
            return {
                'file_path': str(pdf_path),
                'file_name': pdf_path.name,
                'text': '',
                'chunks': [],
                'word_count': 0,
                'success': False
            }
        
        # Create chunks
        chunks = self.chunk_text(text, chunk_size, overlap)
        
        # Extract asset reference from filename (assuming UUID format)
        asset_ref = pdf_path.stem  # filename without extension
        
        return {
            'file_path': str(pdf_path),
            'file_name': pdf_path.name,
            'asset_ref': asset_ref,
            'text': text,
            'chunks': chunks,
            'word_count': len(text.split()),
            'chunk_count': len(chunks),
            'success': True
        }
    
    def batch_process_pdfs(self, pdf_directory: Path, chunk_size: int = 1000, overlap: int = 200) -> List[Dict]:
        """Process all PDF files in a directory"""
        pdf_files = list(pdf_directory.glob("*.pdf"))
        logger.info(f"Found {len(pdf_files)} PDF files to process")
        
        results = []
        for pdf_file in pdf_files:
            try:
                result = self.process_pdf(pdf_file, chunk_size, overlap)
                results.append(result)
            except Exception as e:
                logger.error(f"Error processing {pdf_file}: {e}")
                results.append({
                    'file_path': str(pdf_file),
                    'file_name': pdf_file.name,
                    'text': '',
                    'chunks': [],
                    'word_count': 0,
                    'success': False,
                    'error': str(e)
                })
        
        return results
