"""
RAG System Core Module
Main RAG implementation combining all components
"""
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
import openai
from config import Config
from pdf_processor.pdf_extractor import PDFProcessor
from metadata_processor.metadata_extractor import MetadataProcessor
from vector_store.chroma_manager import VectorStore

logger = logging.getLogger(__name__)

class RAGSystem:
    """Main RAG system implementation"""
    
    def __init__(self):
        self.config = Config()
        self.pdf_processor = PDFProcessor()
        self.metadata_processor = MetadataProcessor()
        self.vector_store = VectorStore()
        self._initialize_llm()
    
    def _initialize_llm(self):
        """Initialize language model"""
        if self.config.OPENAI_API_KEY:
            openai.api_key = self.config.OPENAI_API_KEY
            self.llm_available = True
            logger.info("OpenAI LLM initialized")
        else:
            self.llm_available = False
            logger.warning("No OpenAI API key found, LLM features disabled")
    
    def setup_vector_store(self, collection_name: str = "digital_archive") -> None:
        """Initialize the vector store"""
        try:
            self.vector_store.create_collection(collection_name)
            logger.info("Vector store setup complete")
        except Exception as e:
            logger.error(f"Failed to setup vector store: {e}")
            raise
    
    def ingest_pdfs(self, pdf_directory: Path) -> Dict[str, Any]:
        """Ingest PDF files into the vector store"""
        logger.info(f"Ingesting PDFs from {pdf_directory}")
        
        # Process PDFs
        pdf_results = self.pdf_processor.batch_process_pdfs(
            pdf_directory, 
            self.config.CHUNK_SIZE, 
            self.config.CHUNK_OVERLAP
        )
        
        # Prepare documents for vector store
        documents = []
        successful_pdfs = 0
        
        for result in pdf_results:
            if result['success'] and result['chunks']:
                # Add asset reference if available from filename
                asset_ref = self._extract_asset_ref_from_filename(result['file_name'])
                if asset_ref:
                    result['asset_ref'] = asset_ref
                    result['preservica_url'] = f"https://icaew.access.preservica.com/portal/asset/sdb%3AIO%7C{asset_ref}"
                    
                    # Load metadata from JSON file if it exists
                    metadata_file = Path(pdf_directory) / f"{asset_ref}_metadata.json"
                    if metadata_file.exists():
                        try:
                            import json
                            with open(metadata_file, 'r') as f:
                                metadata = json.load(f)
                                # Add metadata fields to the result
                                result['title'] = metadata.get('title', '')
                                result['description'] = metadata.get('description', '')
                                result['security_tag'] = metadata.get('security_tag', '')
                                result['parent_ref'] = metadata.get('parent_ref', '')
                                result['created_date'] = metadata.get('created_date', '')
                                result['modified_date'] = metadata.get('modified_date', '')
                        except Exception as e:
                            logger.warning(f"Failed to load metadata for {asset_ref}: {e}")
                
                documents.append(result)
                successful_pdfs += 1
        
        # Add to vector store
        if documents:
            self.vector_store.add_documents(documents)
        
        return {
            'total_pdfs': len(pdf_results),
            'successful_pdfs': successful_pdfs,
            'total_chunks': sum(len(doc['chunks']) for doc in documents),
            'documents_added': len(documents)
        }
    
    def ingest_metadata(self, asset_refs: List[str]) -> Dict[str, Any]:
        """Ingest metadata into the vector store"""
        logger.info(f"Ingesting metadata for {len(asset_refs)} assets")
        
        # Extract metadata
        metadata_results = self.metadata_processor.batch_extract_metadata(asset_refs)
        
        # Prepare documents for vector store
        documents = []
        successful_assets = 0
        
        for metadata in metadata_results:
            if 'error' not in metadata:
                searchable_text = self.metadata_processor.create_searchable_metadata_text(metadata)
                if searchable_text:
                    metadata['searchable_text'] = searchable_text
                    documents.append(metadata)
                    successful_assets += 1
        
        # Add to vector store
        if documents:
            self.vector_store.add_documents(documents)
        
        return {
            'total_assets': len(asset_refs),
            'successful_assets': successful_assets,
            'documents_added': len(documents)
        }
    
    def _extract_asset_ref_from_filename(self, filename: str) -> Optional[str]:
        """Extract asset reference from filename (if using asset ref naming)"""
        # This assumes filenames are in format: asset_ref.pdf
        # You may need to adjust this based on your naming convention
        try:
            return Path(filename).stem
        except:
            return None
    
    def _get_adaptive_context_size(self, query: str) -> int:
        """Determine optimal context size based on query characteristics"""
        query_lower = query.lower()
        
        # Complex query indicators
        complex_indicators = [
            'compare', 'difference', 'similarities', 'versus', 'vs',
            'analyze', 'analysis', 'evaluate', 'assess',
            'comprehensive', 'detailed', 'thorough',
            'multiple', 'various', 'different types',
            'pros and cons', 'advantages and disadvantages',
            'how does', 'what are the', 'explain the relationship'
        ]
        
        # Simple query indicators
        simple_indicators = [
            'what is', 'who is', 'when', 'where',
            'define', 'definition', 'meaning',
            'yes or no', 'true or false'
        ]
        
        # Count indicators
        complex_count = sum(1 for indicator in complex_indicators if indicator in query_lower)
        simple_count = sum(1 for indicator in simple_indicators if indicator in query_lower)
        
        # Query length factor
        word_count = len(query.split())
        
        # Determine context size
        if complex_count > 0 or word_count > 10:
            return 12  # More context for complex queries
        elif simple_count > 0 or word_count <= 5:
            return 6   # Less context for simple queries
        else:
            return 8   # Default moderate context
    
    def search(self, query: str, n_results: int = 8, source_filter: Optional[str] = None) -> Dict[str, Any]:
        """Search the vector store"""
        # Adaptive context sizing based on query complexity
        if n_results == 8:  # Default case
            n_results = self._get_adaptive_context_size(query)
        
        filter_dict = None
        if source_filter:
            filter_dict = {"source": source_filter}
        
        search_results = self.vector_store.search(query, n_results, filter_dict)
        
        # Enhance results with additional context
        enhanced_results = []
        for result in search_results['results']:
            enhanced_result = result.copy()
            
            # Add Preservica link if available
            metadata = result['metadata']
            if 'preservica_url' in metadata and metadata['preservica_url']:
                enhanced_result['preservica_link'] = metadata['preservica_url']
            
            # Add source-specific information
            if metadata.get('source') == 'pdf':
                enhanced_result['file_info'] = {
                    'file_name': metadata.get('file_name', ''),
                    'chunk_index': metadata.get('chunk_index', 0),
                    'total_chunks': metadata.get('total_chunks', 0)
                }
            elif metadata.get('source') == 'metadata':
                enhanced_result['asset_info'] = {
                    'asset_ref': metadata.get('asset_ref', ''),
                    'title': metadata.get('title', ''),
                    'created_date': metadata.get('created_date', '')
                }
            
            enhanced_results.append(enhanced_result)
        
        return {
            'query': query,
            'results': enhanced_results,
            'total_results': len(enhanced_results),
            'source_filter': source_filter
        }
    
    def generate_response(self, query: str, context_results: List[Dict[str, Any]], 
                         max_context_length: int = 4000) -> Dict[str, Any]:
        """Generate RAG response using LLM"""
        if not self.llm_available:
            return {
                'response': 'LLM not available. Please configure OpenAI API key.',
                'context_used': len(context_results),
                'preservica_links': []
            }
        
        # Check context quality before generating response
        context_quality = self._check_context_quality(context_results, query)
        
        # Log context quality results
        if context_quality['warnings']:
            logger.warning(f"Context quality warnings: {context_quality['warnings']}")
        if context_quality['suggestions']:
            logger.info(f"Context quality suggestions: {context_quality['suggestions']}")
        
        # Prepare context
        context_text = self._prepare_context(context_results, max_context_length)
        
        # Generate response
        try:
            logger.info(f"Starting OpenAI API call for query: {query}")
            logger.info(f"Context length: {len(context_text)}")
            
            response = openai.chat.completions.create(
                model=self.config.LLM_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": """You are a helpful assistant for a digital archive. You MUST follow these strict rules:

GROUNDING RULES:
1. ONLY use information that is explicitly provided in the context below
2. NEVER add information from your training data or general knowledge
3. If the context doesn't contain enough information to answer the question, say "I cannot find sufficient information in the provided documents to answer this question"
4. Always cite specific sources using "(insert link)" placeholders
5. If you're uncertain about any information, explicitly state your uncertainty

RESPONSE FORMAT:
- Base your answer ONLY on the provided context
- Use direct quotes from the context when possible
- When referencing sources, use the exact placeholder "(insert link)" for each source
- Do NOT use any other format like [Source 1: pdf - filename.pdf] or similar
- If the context is insufficient, clearly state what information is missing

Remember: It's better to say "I don't know" than to provide incorrect information."""
                    },
                    {
                        "role": "user",
                        "content": f"Context:\n{context_text}\n\nQuestion: {query}"
                    }
                ],
                max_tokens=1000,
                temperature=0.1  # Lower temperature for more consistent, grounded responses
            )
            
            logger.info(f"OpenAI API call completed successfully")
            logger.info(f"Response type: {type(response)}")
            
            if not response:
                raise ValueError("No response from OpenAI API")
            
            if not hasattr(response, 'choices'):
                raise ValueError("Response has no choices attribute")
            
            if not response.choices:
                raise ValueError("Response choices is empty")
            
            logger.info(f"Number of choices: {len(response.choices)}")
            
            choice = response.choices[0]
            logger.info(f"First choice type: {type(choice)}")
            
            if not hasattr(choice, 'message'):
                raise ValueError("Choice has no message attribute")
            
            if not choice.message:
                raise ValueError("Choice message is None")
            
            logger.info(f"Message type: {type(choice.message)}")
            
            if not hasattr(choice.message, 'content'):
                raise ValueError("Message has no content attribute")
            
            response_text = choice.message.content
            
            if response_text is None:
                raise ValueError("Message content is None")
            
            logger.info(f"Response text length: {len(response_text) if response_text else 0}")
            
            # Validate response grounding
            try:
                validation_result = self._validate_response_grounding(response_text, context_results)
                
                # Log validation results
                if validation_result['warnings']:
                    logger.warning(f"Response validation warnings: {validation_result['warnings']}")
                if validation_result['suggestions']:
                    logger.info(f"Response validation suggestions: {validation_result['suggestions']}")
            except Exception as e:
                logger.error(f"Error in response validation: {e}")
                validation_result = {'is_grounded': True, 'confidence_score': 1.0, 'warnings': [], 'suggestions': []}
            
            # Replace (insert link) placeholders with actual Preservica links
            try:
                response_text = self._replace_link_placeholders(response_text, context_results)
            except Exception as e:
                logger.error(f"Error in link replacement: {e}")
                # Continue with original response text
            
            # Extract Preservica links from context
            preservica_links = []
            for result in context_results:
                if 'preservica_link' in result:
                    preservica_links.append({
                        'url': result['preservica_link'],
                        'title': result['metadata'].get('title', ''),
                        'source': result['metadata'].get('source', '')
                    })
            
            return {
                'query': query,
                'response': response_text,
                'search_results': context_results,
                'total_search_results': len(context_results),
                'context_used': len(context_results),
                'preservica_links': preservica_links,
                'model_used': self.config.LLM_MODEL,
                'quality_metrics': {
                    'context_quality': context_quality,
                    'response_validation': validation_result
                }
            }
            
        except Exception as e:
            logger.error(f"LLM response generation failed: {e}")
            return {
                'query': query,
                'response': f'Error generating response: {str(e)}',
                'search_results': context_results,
                'total_search_results': len(context_results),
                'context_used': len(context_results),
                'preservica_links': [],
                'model_used': self.config.LLM_MODEL
            }
    
    def _prepare_context(self, results: List[Dict[str, Any]], max_length: int) -> str:
        """Prepare context text from search results"""
        context_parts = []
        current_length = 0
        
        for i, result in enumerate(results):
            doc_text = result['document']
            metadata = result['metadata']
            
            # Add source information
            source_info = f"[Source {i+1}: {metadata.get('source', 'unknown')}"
            if metadata.get('source') == 'pdf':
                source_info += f" - {metadata.get('file_name', 'unknown file')}"
            elif metadata.get('source') == 'metadata':
                source_info += f" - {metadata.get('title', 'unknown asset')}"
            source_info += "]"
            
            # Check if adding this would exceed max length
            if current_length + len(doc_text) + len(source_info) > max_length:
                break
            
            context_parts.append(f"{source_info}\n{doc_text}")
            current_length += len(doc_text) + len(source_info)
        
        return "\n\n".join(context_parts)
    
    def _validate_response_grounding(self, response_text: str, context_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Validate that the response is properly grounded in the provided context"""
        validation_result = {
            'is_grounded': True,
            'confidence_score': 1.0,
            'warnings': [],
            'suggestions': []
        }
        
        # Check if response contains uncertainty indicators
        uncertainty_phrases = [
            "I don't know", "I cannot find", "insufficient information", 
            "not provided in the context", "unclear from the documents",
            "I'm not sure", "cannot determine", "not specified"
        ]
        
        has_uncertainty = any(phrase.lower() in response_text.lower() for phrase in uncertainty_phrases)
        if has_uncertainty:
            validation_result['confidence_score'] = 0.7
            validation_result['suggestions'].append("Response contains uncertainty indicators - this is good for preventing hallucinations")
        
        # Check for source citations
        has_citations = "(insert link)" in response_text or "Source" in response_text
        if not has_citations and len(context_results) > 0:
            validation_result['warnings'].append("Response lacks source citations")
            validation_result['confidence_score'] *= 0.8
        
        # Check for context length vs response length ratio
        if context_results:
            context_length = sum(len(result.get('document', '')) if result and isinstance(result, dict) else 0 for result in context_results)
        else:
            context_length = 0
        response_length = len(response_text)
        
        if context_length > 0:
            ratio = response_length / context_length
            if ratio > 0.5:  # Response is more than 50% of context length
                validation_result['warnings'].append("Response length is high relative to context - may indicate hallucination")
                validation_result['confidence_score'] *= 0.9
        
        return validation_result
    
    def _check_context_quality(self, context_results: List[Dict[str, Any]], query: str) -> Dict[str, Any]:
        """Check the quality and relevance of the retrieved context"""
        quality_result = {
            'is_sufficient': True,
            'relevance_score': 1.0,
            'warnings': [],
            'suggestions': []
        }
        
        if not context_results:
            quality_result['is_sufficient'] = False
            quality_result['warnings'].append("No context retrieved for query")
            quality_result['relevance_score'] = 0.0
            return quality_result
        
        # Check context length
        total_context_length = sum(len(result.get('document', '')) for result in context_results)
        if total_context_length < 100:
            quality_result['warnings'].append("Very short context retrieved - may be insufficient")
            quality_result['relevance_score'] *= 0.7
        
        # Check for low similarity scores (if available)
        low_similarity_count = 0
        for result in context_results:
            if 'distance' in result and result['distance'] > 0.8:  # High distance = low similarity
                low_similarity_count += 1
        
        if low_similarity_count > len(context_results) * 0.5:
            quality_result['warnings'].append("Many low-similarity results - context may not be relevant")
            quality_result['relevance_score'] *= 0.6
        
        # Check for query-context alignment
        query_words = set(query.lower().split())
        context_text = ' '.join(result.get('document', '') for result in context_results).lower()
        context_words = set(context_text.split())
        
        overlap = len(query_words.intersection(context_words))
        if overlap < len(query_words) * 0.3:  # Less than 30% word overlap
            quality_result['warnings'].append("Low word overlap between query and context")
            quality_result['relevance_score'] *= 0.8
        
        return quality_result
    
    def _replace_link_placeholders(self, response_text: str, context_results: List[Dict[str, Any]]) -> str:
        """Replace (insert link) placeholders with actual Preservica links"""
        if not context_results:
            return response_text
        
        # Create a mapping of file names to Preservica URLs
        link_mapping = {}
        for result in context_results:
            metadata = result.get('metadata', {})
            file_name = metadata.get('file_name', '')
            preservica_url = metadata.get('preservica_url', '')
            if file_name and preservica_url:
                link_mapping[file_name] = preservica_url
        
        # Replace various link placeholders with actual links
        for file_name, url in link_mapping.items():
            # Handle different placeholder formats
            placeholders = [
                "(insert link)",
                "(Insert Preservica link here)",
                "(insert link here)",
                "(Insert link here)"
            ]
            
            link_text = f'<a href="{url}" target="_blank">{file_name}</a>'
            for placeholder in placeholders:
                response_text = response_text.replace(placeholder, link_text)
        
        return response_text
    
    def query(self, query: str, n_results: int = 5, generate_response: bool = True, 
              source_filter: Optional[str] = None) -> Dict[str, Any]:
        """Main query method combining search and response generation"""
        # Search for relevant documents
        search_results = self.search(query, n_results, source_filter)
        
        result = {
            'query': query,
            'search_results': search_results['results'],
            'total_search_results': search_results['total_results']
        }
        
        # Generate response if requested and LLM is available
        if generate_response and search_results['results']:
            response = self.generate_response(query, search_results['results'])
            result.update(response)
        
        return result
    
    def get_system_stats(self) -> Dict[str, Any]:
        """Get system statistics"""
        vector_stats = self.vector_store.get_collection_stats()
        
        return {
            'vector_store': vector_stats,
            'llm_available': self.llm_available,
            'config': {
                'chunk_size': self.config.CHUNK_SIZE,
                'chunk_overlap': self.config.CHUNK_OVERLAP,
                'embedding_model': self.config.EMBEDDING_MODEL,
                'llm_model': self.config.LLM_MODEL
            }
        }
