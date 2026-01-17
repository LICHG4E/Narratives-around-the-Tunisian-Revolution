"""
Main RAG pipeline - connects all components to answer questions.
"""

from typing import Dict, List, Optional, Any
from pathlib import Path
from dataclasses import dataclass, field
import time

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils.logger import get_logger, Timer
from src.utils.config import load_config, get_default_config
from src.embeddings.embed import EmbeddingGenerator
from src.vectordb.chromadb_store import ChromaDBStore
from src.retrieval.retriever import Retriever, RetrievalResponse
from src.llm.generator import LLMGenerator, LLMResponse, MockLLMGenerator, LMStudioGenerator
from src.pipeline.intent import IntentClassifier, IntentResult, IntentType

logger = get_logger("pipeline")


@dataclass
class RAGResponse:
    """
    Complete RAG response with answer, sources, and metadata.
    """
    query: str
    answer: str
    sources: List[Dict[str, Any]]
    confidence: float
    intent: str
    language: Optional[str]
    processing_time: float
    refused: bool = False
    refusal_reason: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'query': self.query,
            'answer': self.answer,
            'sources': self.sources,
            'confidence': self.confidence,
            'intent': self.intent,
            'language': self.language,
            'processing_time': self.processing_time,
            'refused': self.refused,
            'refusal_reason': self.refusal_reason,
            'metadata': self.metadata,
        }
    
    def format_for_display(self) -> str:
        """Format response for human-readable display."""
        output = []
        
        output.append(f"📝 Query: {self.query}")
        output.append(f"🌐 Language: {self.language or 'Unknown'}")
        output.append(f"🎯 Intent: {self.intent}")
        output.append("")
        
        if self.refused:
            output.append(f"⚠️ Response declined: {self.refusal_reason}")
        else:
            output.append("💬 Answer:")
            output.append(self.answer)
            output.append("")
            
            if self.sources:
                output.append(f"📚 Sources ({len(self.sources)}):")
                for i, source in enumerate(self.sources, 1):
                    title = source.get('title', source.get('chunk_id', f'Source {i}'))
                    sim = source.get('similarity', 0)
                    output.append(f"  [{i}] {title} (relevance: {sim:.2f})")
            
            output.append("")
            output.append(f"🎯 Confidence: {self.confidence:.1%}")
        
        output.append(f"⏱️ Time: {self.processing_time:.2f}s")
        
        return '\n'.join(output)


class RAGPipeline:
    """
    Complete RAG pipeline for the Tunisian Heritage system.
    Orchestrates all components from query to answer.
    """
    
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        use_mock_llm: bool = False
    ):
        """
        Initialize the RAG pipeline.
        
        Args:
            config: Configuration dictionary (loads from file if None)
            use_mock_llm: Use mock LLM for testing without Ollama
        """
        # Load configuration
        if config is None:
            try:
                self.config = load_config()
            except FileNotFoundError:
                logger.warning("Config file not found, using defaults")
                self.config = get_default_config()
        else:
            self.config = config
        
        # Initialize components
        self._init_components(use_mock_llm)
    
    def _init_components(self, use_mock_llm: bool):
        """Initialize all pipeline components with error handling."""
        logger.info("Initializing RAG pipeline components...")
        
        # Track component status
        self._component_status = {
            'intent_classifier': False,
            'embedder': False,
            'vector_store': False,
            'retriever': False,
            'llm': False,
        }
        
        # Intent classifier
        try:
            self.intent_classifier = IntentClassifier(self.config)
            self._component_status['intent_classifier'] = True
            logger.info("✓ Intent classifier ready")
        except Exception as e:
            logger.error(f"✗ Intent classifier failed: {e}")
            # Create a fallback intent classifier that always returns FACTUAL
            self.intent_classifier = self._create_fallback_intent_classifier()
        
        # Embedding generator
        try:
            self.embedder = EmbeddingGenerator(self.config)
            self._component_status['embedder'] = True
            logger.info(f"✓ Embedder ready (dim={self.embedder.dimension})")
        except Exception as e:
            logger.error(f"✗ Embedder failed: {e}")
            raise RuntimeError(f"Cannot initialize RAG pipeline without embedder: {e}")
        
        # Vector store
        try:
            self.vector_store = ChromaDBStore(self.config)
            stats = self.vector_store.get_stats()
            self._component_status['vector_store'] = True
            logger.info(f"✓ Vector store ready ({stats.get('total_chunks', 0)} chunks)")
        except Exception as e:
            logger.error(f"✗ Vector store failed: {e}")
            raise RuntimeError(f"Cannot initialize RAG pipeline without vector store: {e}")
        
        # Retriever
        try:
            self.retriever = Retriever(self.embedder, self.vector_store, self.config)
            self._component_status['retriever'] = True
            logger.info("✓ Retriever ready")
        except Exception as e:
            logger.error(f"✗ Retriever failed: {e}")
            raise RuntimeError(f"Cannot initialize RAG pipeline without retriever: {e}")
        
        # LLM Generator - try LM Studio first, then Ollama, then mock
        try:
            if use_mock_llm:
                self.llm = MockLLMGenerator(self.config)
                self._component_status['llm'] = True
                logger.info("✓ Mock LLM ready (test mode)")
            else:
                # Try LM Studio first (usually on port 1234)
                lm_studio = LMStudioGenerator(self.config)
                if lm_studio.is_available():
                    self.llm = lm_studio
                    self._component_status['llm'] = True
                    logger.info(f"✓ LM Studio ready ({lm_studio.model_name})")
                else:
                    # Try Ollama
                    ollama_gen = LLMGenerator(self.config)
                    if ollama_gen.is_available():
                        self.llm = ollama_gen
                        self._component_status['llm'] = True
                        logger.info(f"✓ Ollama ready ({ollama_gen.model_name})")
                    else:
                        logger.warning("⚠ No LLM available - using mock")
                        self.llm = MockLLMGenerator(self.config)
                        self._component_status['llm'] = True
        except Exception as e:
            logger.warning(f"⚠ LLM initialization failed: {e} - using mock")
            self.llm = MockLLMGenerator(self.config)
            self._component_status['llm'] = True
        
        # Summary
        ready_count = sum(1 for v in self._component_status.values() if v)
        total_count = len(self._component_status)
        logger.info(f"RAG pipeline initialized: {ready_count}/{total_count} components ready")
    
    def _create_fallback_intent_classifier(self):
        """Create a minimal fallback intent classifier."""
        class FallbackIntentClassifier:
            def classify(self, query: str) -> IntentResult:
                return IntentResult(
                    intent=IntentType.FACTUAL,
                    confidence=0.5,
                    language=None,
                    should_refuse=False,
                    refusal_reason=None,
                    query_entities=[],
                )
            
            def get_routing_suggestion(self, intent_result: IntentResult) -> Dict[str, Any]:
                return {
                    'retrieval_top_k': 5,
                    'preferred_language': None,
                }
        
        return FallbackIntentClassifier()
    
    def get_component_status(self) -> Dict[str, bool]:
        """Get the initialization status of each component."""
        return self._component_status.copy()
    
    def is_healthy(self) -> bool:
        """Check if all critical components are working."""
        critical = ['embedder', 'vector_store', 'retriever']
        return all(self._component_status.get(c, False) for c in critical)
    
    def process_query(
        self,
        query: str,
        top_k: Optional[int] = None,
        language_filter: Optional[str] = None,
        skip_intent_check: bool = False
    ) -> RAGResponse:
        """
        Process a user query through the full RAG pipeline.
        
        Args:
            query: User's question
            top_k: Number of sources to retrieve
            language_filter: Filter by specific language
            skip_intent_check: Skip intent classification (useful for testing)
            
        Returns:
            RAGResponse with answer and metadata
        """
        start_time = time.time()
        
        # Validate input
        if not query or not query.strip():
            return RAGResponse(
                query=query or "",
                answer="Please provide a question.",
                sources=[],
                confidence=0.0,
                intent="INVALID",
                language=None,
                processing_time=time.time() - start_time,
                refused=True,
                refusal_reason="Empty query",
            )
        
        query = query.strip()
        
        try:
            # Step 1: Intent Classification
            if not skip_intent_check:
                try:
                    intent_result = self.intent_classifier.classify(query)
                except Exception as e:
                    logger.warning(f"Intent classification failed: {e}")
                    intent_result = IntentResult(
                        intent=IntentType.FACTUAL,
                        confidence=0.5,
                        language=None,
                        should_refuse=False,
                        refusal_reason=None,
                        query_entities=[],
                    )
                
                # Check if we should refuse
                if intent_result.should_refuse:
                    return RAGResponse(
                        query=query,
                        answer="",
                        sources=[],
                        confidence=0.0,
                        intent=intent_result.intent.value,
                        language=intent_result.language,
                        processing_time=time.time() - start_time,
                        refused=True,
                        refusal_reason=intent_result.refusal_reason,
                    )
            else:
                intent_result = IntentResult(
                    intent=IntentType.FACTUAL,
                    confidence=1.0,
                    language=None,
                    should_refuse=False,
                    refusal_reason=None,
                    query_entities=[],
                )
            
            # Get routing suggestions
            try:
                routing = self.intent_classifier.get_routing_suggestion(intent_result)
                retrieval_top_k = top_k or routing['retrieval_top_k']
            except Exception as e:
                logger.warning(f"Routing failed: {e}")
                retrieval_top_k = top_k or 5
                routing = {'preferred_language': None}
            
            # Step 2: Evidence Retrieval
            try:
                retrieval_response = self.retriever.retrieve(
                    query=query,
                    top_k=retrieval_top_k,
                    language_filter=language_filter or routing.get('preferred_language'),
                )
            except Exception as e:
                logger.error(f"Retrieval failed: {e}")
                return RAGResponse(
                    query=query,
                    answer="I encountered an error while searching for information. Please try again.",
                    sources=[],
                    confidence=0.0,
                    intent=intent_result.intent.value,
                    language=intent_result.language,
                    processing_time=time.time() - start_time,
                    metadata={'error': 'retrieval_failed', 'error_detail': str(e)},
                )
        
            # Step 3: Check if we have relevant results
            if not retrieval_response.results:
                return RAGResponse(
                    query=query,
                    answer="I couldn't find any relevant information in my knowledge base to answer this question. Could you try rephrasing or ask about a different aspect of the Tunisian Revolution?",
                    sources=[],
                    confidence=0.2,
                    intent=intent_result.intent.value,
                    language=intent_result.language or retrieval_response.query_language,
                    processing_time=time.time() - start_time,
                    metadata={'retrieval_empty': True},
                )
            
            # Step 4: Pack context for LLM
            try:
                context_chunks = self._pack_context(retrieval_response.results)
            except Exception as e:
                logger.warning(f"Context packing failed: {e}")
                context_chunks = []
            
            # Step 5: Generate answer with LLM
            try:
                llm_response = self.llm.generate(
                    query=query,
                    context_chunks=context_chunks,
                )
            except Exception as e:
                logger.error(f"LLM generation failed: {e}")
                # Return sources without LLM answer
                sources = [
                    {
                        'chunk_id': r.chunk_id,
                        'title': r.metadata.get('title', 'Unknown'),
                        'similarity': r.similarity,
                        'language': r.metadata.get('language'),
                        'preview': r.content[:200] + '...' if len(r.content) > 200 else r.content,
                    }
                    for r in retrieval_response.results
                ]
                return RAGResponse(
                    query=query,
                    answer="I found relevant information but couldn't generate a response. Here are the sources I found.",
                    sources=sources,
                    confidence=0.3,
                    intent=intent_result.intent.value,
                    language=intent_result.language or retrieval_response.query_language,
                    processing_time=time.time() - start_time,
                    metadata={'error': 'llm_generation_failed', 'error_detail': str(e)},
                )
            
            # Step 6: Format final response
            sources = [
                {
                    'chunk_id': r.chunk_id,
                    'title': r.metadata.get('title', 'Unknown'),
                    'similarity': r.similarity,
                    'language': r.metadata.get('language'),
                    'preview': r.content[:200] + '...' if len(r.content) > 200 else r.content,
                }
                for r in retrieval_response.results
            ]
            
            return RAGResponse(
                query=query,
                answer=llm_response.answer,
                sources=sources,
                confidence=llm_response.confidence,
                intent=intent_result.intent.value,
                language=intent_result.language or retrieval_response.query_language,
                processing_time=time.time() - start_time,
                metadata={
                    'sources_cited_by_llm': llm_response.sources_cited,
                    'model_used': llm_response.model_used,
                    'tokens_used': llm_response.tokens_used,
                    'query_entities': intent_result.query_entities,
                },
            )
            
        except Exception as e:
            logger.exception(f"Unexpected error in process_query: {e}")
            return RAGResponse(
                query=query,
                answer="An unexpected error occurred while processing your query. Please try again.",
                sources=[],
                confidence=0.0,
                intent="ERROR",
                language=None,
                processing_time=time.time() - start_time,
                refused=True,
                refusal_reason=f"Internal error: {str(e)}",
                metadata={'error': 'unexpected', 'error_detail': str(e)},
            )
    
    def _pack_context(self, results: List) -> List[Dict[str, Any]]:
        """Pack retrieval results into context format for LLM."""
        context = []
        
        for result in results:
            context.append({
                'chunk_id': result.chunk_id,
                'content': result.content,
                'metadata': result.metadata,
            })
        
        return context
    
    def batch_process(
        self,
        queries: List[str],
        **kwargs
    ) -> List[RAGResponse]:
        """
        Process multiple queries.
        
        Args:
            queries: List of questions
            **kwargs: Arguments passed to process_query
            
        Returns:
            List of RAGResponse objects
        """
        responses = []
        
        for query in queries:
            response = self.process_query(query, **kwargs)
            responses.append(response)
        
        return responses
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get status of all pipeline components."""
        return {
            'embedder': {
                'model': self.embedder.model_name,
                'dimension': self.embedder.dimension,
                'device': str(self.embedder.device),
            },
            'vector_store': self.vector_store.get_stats(),
            'llm': {
                'model': self.llm.model_name,
                'available': self.llm.is_available(),
            },
            'config_loaded': True,
        }


def create_pipeline(
    config_path: Optional[str] = None,
    use_mock_llm: bool = False
) -> RAGPipeline:
    """
    Convenience function to create a RAG pipeline.
    
    Args:
        config_path: Path to configuration file
        use_mock_llm: Use mock LLM for testing
        
    Returns:
        Initialized RAGPipeline
    """
    if config_path:
        config = load_config(config_path)
    else:
        config = None
    
    return RAGPipeline(config, use_mock_llm)


if __name__ == "__main__":
    # Interactive testing
    import sys
    
    print("="*60)
    print("Tunisian Heritage RAG System - Pipeline Test")
    print("="*60)
    
    # Try to create pipeline (with mock LLM for quick testing)
    try:
        pipeline = create_pipeline(use_mock_llm='--mock' in sys.argv)
        print("\nPipeline initialized!")
        print(f"Status: {pipeline.get_system_status()}")
    except Exception as e:
        print(f"Error initializing pipeline: {e}")
        sys.exit(1)
    
    # Test queries
    test_queries = [
        "When did the Tunisian Revolution start?",
        "Who was Mohamed Bouazizi?",
        "Why did Ben Ali flee?",
        "What is your opinion on democracy?",  # Should refuse
        "How do I make pizza?",  # Off-topic
    ]
    
    print("\n" + "="*60)
    print("Running test queries...")
    print("="*60)
    
    for query in test_queries:
        print(f"\n{'-'*60}")
        response = pipeline.process_query(query)
        print(response.format_for_display())
