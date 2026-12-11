"""
Vector Store Module
Handles vector database operations using ChromaDB
"""
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings
import openai
from config import Config

logger = logging.getLogger(__name__)

class VectorStore:
    """Manages vector database operations"""
    
    def __init__(self):
        self.config = Config()
        self.client = None
        self.collection = None
        self.embedding_model = None
        self._initialize_chroma()
        self._initialize_embedding_model()
    
    def _initialize_chroma(self):
        """Initialize ChromaDB client"""
        try:
            self.client = chromadb.PersistentClient(
                path=str(self.config.CHROMA_PERSIST_DIR),
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
            logger.info("ChromaDB client initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}")
            raise
    
    def _initialize_embedding_model(self):
        """Initialize embedding model"""
        try:
            # Use OpenAI embeddings if API key is available
            if self.config.OPENAI_API_KEY:
                openai.api_key = self.config.OPENAI_API_KEY
                self.embedding_model = "openai"
                logger.info("Using OpenAI embeddings")
            else:
                # Fallback to sentence transformers (a large library, so only
                # imported when there is no OpenAI key)
                from sentence_transformers import SentenceTransformer
                self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
                logger.info("Using SentenceTransformer embeddings")
        except Exception as e:
            logger.error(f"Failed to initialize embedding model: {e}")
            raise
    
    def create_collection(self, collection_name: str = "digital_archive") -> None:
        """Create or get collection"""
        try:
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"description": "Digital archive RAG collection"}
            )
            logger.info(f"Collection '{collection_name}' ready")
        except Exception as e:
            logger.error(f"Failed to create collection: {e}")
            raise
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for texts"""
        if self.embedding_model == "openai":
            return self._generate_openai_embeddings(texts)
        else:
            return self._generate_sentence_transformer_embeddings(texts)
    
    def _generate_openai_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using OpenAI API"""
        try:
            # Process in batches to avoid token limits
            batch_size = 100  # Adjust based on your needs
            embeddings = []
            
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                response = openai.embeddings.create(
                    model=self.config.EMBEDDING_MODEL,
                    input=batch
                )
                batch_embeddings = [embedding.embedding for embedding in response.data]
                embeddings.extend(batch_embeddings)
            
            return embeddings
        except Exception as e:
            logger.error(f"OpenAI embedding generation failed: {e}")
            # Fallback to sentence transformers
            return self._generate_sentence_transformer_embeddings(texts)
    
    def _generate_sentence_transformer_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using SentenceTransformer"""
        try:
            embeddings = self.embedding_model.encode(texts)
            return embeddings.tolist()
        except Exception as e:
            logger.error(f"SentenceTransformer embedding generation failed: {e}")
            raise
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        """Add documents to the vector store"""
        if not self.collection:
            raise ValueError("Collection not initialized")
        
        texts = []
        metadatas = []
        ids = []
        
        for doc in documents:
            # Handle different document types
            if 'chunks' in doc:  # PDF document with chunks
                for i, chunk in enumerate(doc['chunks']):
                    texts.append(chunk)
                    metadatas.append({
                        'source': 'pdf',
                        'file_name': doc['file_name'],
                        'file_path': doc['file_path'],
                        'chunk_index': i,
                        'total_chunks': len(doc['chunks']),
                        'word_count': doc.get('word_count', 0),
                        'asset_ref': doc.get('asset_ref', ''),
                        'preservica_url': doc.get('preservica_url', ''),
                        'title': doc.get('title', ''),
                        'description': doc.get('description', ''),
                        'security_tag': doc.get('security_tag', ''),
                        'parent_ref': doc.get('parent_ref', ''),
                        'created_date': doc.get('created_date', ''),
                        'modified_date': doc.get('modified_date', '')
                    })
                    ids.append(f"pdf_{doc['file_name']}_{i}")
            
            elif 'searchable_text' in doc:  # Metadata document
                texts.append(doc['searchable_text'])
                metadatas.append({
                    'source': 'metadata',
                    'asset_ref': doc['asset_ref'],
                    'title': doc.get('title', ''),
                    'preservica_url': doc.get('preservica_url', ''),
                    'created_date': doc.get('created_date', ''),
                    'security_tag': doc.get('security_tag', '')
                })
                ids.append(f"metadata_{doc['asset_ref']}")
        
        # Generate embeddings
        logger.info(f"Generating embeddings for {len(texts)} documents")
        embeddings = self.generate_embeddings(texts)
        
        # Add to collection
        try:
            self.collection.add(
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids
            )
            logger.info(f"Successfully added {len(texts)} documents to vector store")
        except Exception as e:
            logger.error(f"Failed to add documents to vector store: {e}")
            raise
    
    def search(self, query: str, n_results: int = 5, filter_dict: Optional[Dict] = None) -> Dict[str, Any]:
        """Search for similar documents"""
        if not self.collection:
            raise ValueError("Collection not initialized")
        
        # Generate query embedding
        query_embeddings = self.generate_embeddings([query])
        
        # Search
        try:
            results = self.collection.query(
                query_embeddings=query_embeddings,
                n_results=n_results,
                where=filter_dict
            )
            
            # Format results
            formatted_results = []
            for i in range(len(results['documents'][0])):
                formatted_results.append({
                    'document': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'distance': results['distances'][0][i],
                    'id': results['ids'][0][i]
                })
            
            return {
                'query': query,
                'results': formatted_results,
                'total_results': len(formatted_results)
            }
        except Exception as e:
            logger.error(f"Search failed: {e}")
            raise
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics"""
        if not self.collection:
            return {'error': 'Collection not initialized'}
        
        try:
            count = self.collection.count()
            return {
                'total_documents': count,
                'collection_name': self.collection.name,
                'embedding_model': self.embedding_model if isinstance(self.embedding_model, str) else 'sentence_transformer'
            }
        except Exception as e:
            logger.error(f"Failed to get collection stats: {e}")
            return {'error': str(e)}
    
    def reset_collection(self) -> None:
        """Reset the collection (delete all documents)"""
        if not self.collection:
            raise ValueError("Collection not initialized")
        
        try:
            self.client.delete_collection(self.collection.name)
            self.create_collection(self.collection.name)
            logger.info("Collection reset successfully")
        except Exception as e:
            logger.error(f"Failed to reset collection: {e}")
            raise
