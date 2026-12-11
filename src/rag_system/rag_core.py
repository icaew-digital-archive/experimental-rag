"""
RAG System Core Module
Main RAG implementation combining all components
"""
import html
import logging
import re
from typing import List, Dict, Any, Optional
from pathlib import Path
import openai
from config import Config
from pdf_processor.pdf_extractor import PDFProcessor
from metadata_processor.metadata_extractor import MetadataProcessor
from vector_store.chroma_manager import VectorStore
from catalogue.catalogue import Catalogue

logger = logging.getLogger(__name__)

class RAGSystem:
    """Main RAG system implementation"""
    
    def __init__(self):
        self.config = Config()
        self.pdf_processor = PDFProcessor()
        self.metadata_processor = MetadataProcessor()
        self.vector_store = VectorStore()
        self.catalogue = None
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
            self.catalogue = Catalogue(self.vector_store)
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
4. Cite the source of every fact with its label, e.g. [S1], placed straight after the fact. Cite several sources as [S1][S3]
5. If you're uncertain about any information, explicitly state your uncertainty

RESPONSE FORMAT:
- Base your answer ONLY on the provided context
- Start with a one or two sentence direct answer to the question
- Then give the supporting detail as a short Markdown bullet list, one point per bullet, with a short **bold** lead-in where it helps
- Use short direct quotes from the context when they add something
- Mention dates and the name of the publication when the context gives them, so the reader knows how current the information is
- The context can hold two kinds of source for the same label: a METADATA RECORD (the archive's title, description and subjects for a whole document) and FULL-TEXT EXCERPTS (passages from the document itself). Use excerpts for detail; use metadata records to say what the archive holds
- If the question asks what the archive holds on a topic, list the relevant items with their dates
- Use only the [S1] style labels for citations: no file names, URLs or "(insert link)" placeholders
- If the context is insufficient, clearly state what information is missing

Remember: It's better to say "I don't know" than to provide incorrect information."""
                    },
                    {
                        "role": "user",
                        "content": f"Context:\n{context_text}\n\nQuestion: {query}"
                    }
                ],
                # Newer models only accept max_completion_tokens (which also covers
                # their internal reasoning) and the default temperature
                max_completion_tokens=4000,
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
            
            # Turn the Markdown answer into HTML, with [S1] citations linked to Preservica
            try:
                response_html, cited_sources = self._render_response(response_text, context_results)
            except Exception as e:
                logger.error(f"Error rendering response: {e}")
                response_html, cited_sources = '<p>' + html.escape(response_text) + '</p>', []
            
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
                'response_html': response_html,
                'cited_sources': cited_sources,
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
        
        labels, _ = self._number_sources(results)
        for result, label in zip(results, labels):
            doc_text = result['document']
            metadata = result['metadata']
            
            # Label each excerpt with its document's number and title; excerpts
            # from the same document share a label
            title = metadata.get('title') or metadata.get('file_name') or 'Untitled document'
            if metadata.get('source') == 'catalogue':
                note = ''
                if metadata.get('ai_description') and not metadata.get('checked'):
                    note = '; description AI-generated, not yet checked by staff'
                source_info = f"[S{label}] {title} (METADATA RECORD{note})"
            else:
                source_info = f"[S{label}] {title} (FULL-TEXT EXCERPT)"
            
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
        has_citations = bool(re.search(r'\[S\d+\]', response_text))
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
    
    @staticmethod
    def _source_key(metadata: Dict[str, Any]) -> str:
        return metadata.get('asset_ref') or metadata.get('file_name') or metadata.get('title') or ''

    @staticmethod
    def _source_url(metadata: Dict[str, Any]) -> str:
        if metadata.get('preservica_url'):
            return metadata['preservica_url']
        ref = metadata.get('asset_ref') or (metadata.get('file_name') or '').rsplit('.', 1)[0]
        return f'https://icaew.access.preservica.com/portal/asset/sdb%3AIO%7C{ref}' if ref else ''

    def _number_sources(self, results: List[Dict[str, Any]]):
        """Give each distinct document a number (1, 2, ...) in order of first appearance.
        Returns the number for each result, and the list of documents."""
        numbers, sources = {}, []
        labels = []
        for result in results:
            metadata = result.get('metadata', {})
            key = self._source_key(metadata)
            if key not in numbers:
                numbers[key] = len(sources) + 1
                sources.append({
                    'number': numbers[key],
                    'title': metadata.get('title') or metadata.get('file_name') or 'Untitled document',
                    'url': self._source_url(metadata),
                    'asset_ref': metadata.get('asset_ref', ''),
                })
            labels.append(numbers[key])
        return labels, sources

    @staticmethod
    def _inline_markdown(text: str) -> str:
        """Bold and italics on text that has already been HTML-escaped."""
        text = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', text)
        text = re.sub(r'(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])', r'<em>\1</em>', text)
        return text

    def _markdown_to_html(self, text: str) -> str:
        """Small Markdown converter for model answers: paragraphs, headings,
        bullet and numbered lists, bold and italics. Everything is escaped first."""
        out, para, list_tag = [], [], None

        def close_para():
            if para:
                out.append('<p>' + self._inline_markdown(' '.join(para)) + '</p>')
                para.clear()

        def close_list():
            nonlocal list_tag
            if list_tag:
                out.append(f'</{list_tag}>')
                list_tag = None

        for raw in text.splitlines():
            line = html.escape(raw.strip(), quote=False)
            bullet = re.match(r'^[-*\u2022]\s+(.*)', line)
            numbered = re.match(r'^\d+[.)]\s+(.*)', line)
            heading = re.match(r'^(#{1,6})\s+(.*)', line)
            if not line:
                close_para()
                close_list()
            elif heading:
                close_para()
                close_list()
                out.append('<h4>' + self._inline_markdown(heading.group(2)) + '</h4>')
            elif bullet or numbered:
                close_para()
                tag = 'ul' if bullet else 'ol'
                if list_tag != tag:
                    close_list()
                    out.append(f'<{tag}>')
                    list_tag = tag
                out.append('<li>' + self._inline_markdown((bullet or numbered).group(1)) + '</li>')
            elif list_tag and out[-1].endswith('</li>'):
                # continuation of the previous list item
                out[-1] = out[-1][:-5] + ' ' + self._inline_markdown(line) + '</li>'
            else:
                para.append(line)
        close_para()
        close_list()
        return '\n'.join(out)

    def _render_response(self, response_text: str, context_results: List[Dict[str, Any]]):
        """Convert the answer to HTML and replace [S1] labels with numbered links.
        Returns the HTML and the sources actually cited, in citation order."""
        _, sources = self._number_sources(context_results)
        by_number = {src['number']: src for src in sources}
        cited, order = [], {}

        def cite(match):
            num = int(match.group(1))
            src = by_number.get(num)
            if not src:
                return ''  # label the model made up: drop it
            if num not in order:
                order[num] = len(order) + 1
                cited.append(dict(src, number=order[num]))
            n = order[num]
            title = html.escape(src['title'])
            return (f'<sup class="cite"><a href="{html.escape(src["url"])}" target="_blank" '
                    f'title="{title}">[{n}]</a></sup>')

        body = self._markdown_to_html(response_text)
        # [S1], [S1, S3], [S1; S3] and runs like [S1][S3]
        body = re.sub(r'\[(S\d+(?:\s*[,;]\s*S?\d+)*)\]',
                      lambda m: ''.join(cite(re.match(r'(\d+)', x.strip().lstrip('S')))
                                        for x in re.split(r'[,;]', m.group(1))),
                      body)
        body = re.sub(r'\s+(<sup class="cite">)', r'\1', body)
        # The web page lists the cited documents itself, using cited_sources
        return body, cited
    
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
    
    # ── Whole-archive search: catalogue first, then read the best matches ──

    def has_full_text(self, asset_ref: str) -> bool:
        got = self.vector_store.collection.get(where={'asset_ref': asset_ref}, limit=1, include=[])
        return bool(got['ids'])

    def add_downloaded_pdf(self, pdf_path: Path, record: Dict[str, Any]) -> int:
        """Extract, chunk and embed one downloaded PDF, labelled with its catalogue record."""
        doc = self.pdf_processor.process_pdf(pdf_path, self.config.CHUNK_SIZE, self.config.CHUNK_OVERLAP)
        if not doc['success'] or not doc['chunks']:
            return 0
        doc.update({
            'asset_ref': record['asset_ref'],
            'preservica_url': record.get('preservica_url', ''),
            'title': record.get('title', ''),
            'description': record.get('description', ''),
            'security_tag': record.get('security_tag', ''),
            'created_date': record.get('date', ''),
        })
        self.vector_store.add_documents([doc])
        return len(doc['chunks'])

    def query_archive(self, query: str, n_catalogue: int = 8, n_read: int = 3,
                      year_from: Optional[int] = None, year_to: Optional[int] = None,
                      content_type: Optional[str] = None) -> Dict[str, Any]:
        """Search the catalogue of public assets, download and read the top few PDFs
        that aren't in the full-text collection yet, then answer from both."""
        if not self.catalogue or not self.catalogue.count():
            raise RuntimeError("The metadata index is empty. Build it first: python src/cli.py build-metadata")

        conditions = []
        if year_from:
            conditions.append({'year': {'$gte': int(year_from)}})
        if year_to:
            conditions.append({'year': {'$lte': int(year_to)}})
        if content_type:
            conditions.append({'content_type': content_type})
        where = conditions[0] if len(conditions) == 1 else ({'$and': conditions} if conditions else None)

        records = self.catalogue.search(query, n_catalogue, where)

        # Read the best-matching PDFs we don't have yet
        read_now, read_failed = [], []
        for r in records:
            if len(read_now) + len(read_failed) >= n_read:
                break
            m = r['metadata']
            if 'pdf' not in (m.get('format') or '') or self.has_full_text(m['asset_ref']):
                continue
            try:
                path = self.catalogue.download_pdf(m['asset_ref'], self.config.PDF_STORAGE_DIR)
                chunks = self.add_downloaded_pdf(path, m) if path else 0
                (read_now if chunks else read_failed).append(m['asset_ref'])
                logger.info(f"Read {m['asset_ref']}: {chunks} chunks")
            except Exception as e:
                logger.error(f"Could not read {m['asset_ref']}: {e}")
                read_failed.append(m['asset_ref'])

        # Full-text passages, only from the matched (public) assets
        refs = [r['metadata']['asset_ref'] for r in records]
        full_text_refs = [ref for ref in refs if self.has_full_text(ref)]
        passages = []
        if full_text_refs:
            where_ft = ({'asset_ref': full_text_refs[0]} if len(full_text_refs) == 1
                        else {'asset_ref': {'$in': full_text_refs}})
            passages = self.vector_store.search(query, 8, where_ft)['results']
            for p in passages:
                p['preservica_link'] = p['metadata'].get('preservica_url', '')

        # Catalogue records first, so source numbers follow the catalogue ranking
        context = records + passages
        result = {
            'query': query,
            'search_results': context,
            'total_search_results': len(context),
            'full_text_refs': full_text_refs,
            'read_now': read_now,
            'read_failed': read_failed,
        }
        if self.llm_available and context:
            result.update(self.generate_response(query, context, max_context_length=16000))
            result['search_results'] = context
            result['total_search_results'] = len(context)
        return result

    def get_system_stats(self) -> Dict[str, Any]:
        """Get system statistics"""
        vector_stats = self.vector_store.get_collection_stats()
        
        return {
            'vector_store': vector_stats,
            'metadata_records': self.catalogue.count() if self.catalogue else 0,
            'llm_available': self.llm_available,
            'config': {
                'chunk_size': self.config.CHUNK_SIZE,
                'chunk_overlap': self.config.CHUNK_OVERLAP,
                'embedding_model': self.config.EMBEDDING_MODEL,
                'llm_model': self.config.LLM_MODEL
            }
        }
