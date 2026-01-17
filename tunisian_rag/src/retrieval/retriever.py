"""
Retrieval module - finds relevant documents for a query using vector search.
"""

from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import numpy as np
from dataclasses import dataclass, field

# Language detection
from langdetect import detect, LangDetectException

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.utils.logger import get_logger, Timer
from src.embeddings.embed import EmbeddingGenerator
from src.vectordb.chromadb_store import ChromaDBStore

logger = get_logger("retrieval")


@dataclass
class RetrievalResult:
    """
    Represents a single retrieval result.
    """
    chunk_id: str
    content: str
    similarity: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    rerank_score: Optional[float] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'chunk_id': self.chunk_id,
            'content': self.content,
            'similarity': self.similarity,
            'metadata': self.metadata,
            'rerank_score': self.rerank_score,
        }


@dataclass  
class RetrievalResponse:
    """
    Complete retrieval response with results and metadata.
    """
    query: str
    query_language: Optional[str]
    results: List[RetrievalResult]
    total_searched: int
    filters_applied: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'query': self.query,
            'query_language': self.query_language,
            'results': [r.to_dict() for r in self.results],
            'total_searched': self.total_searched,
            'filters_applied': self.filters_applied,
        }


class Retriever:
    """
    Semantic retrieval system with filtering and reranking.
    """
    
    def __init__(
        self,
        embedding_generator: EmbeddingGenerator,
        vector_store: ChromaDBStore,
        config: Optional[Dict[str, Any]] = None
    ):
        self.embedder = embedding_generator
        self.vector_store = vector_store
        self.config = config or {}
        
        # Retrieval settings
        retrieval_config = self.config.get('retrieval', {})
        self.top_k = retrieval_config.get('top_k', 5)
        self.rerank_top_k = retrieval_config.get('rerank_top_k', 10)
        self.similarity_threshold = retrieval_config.get('similarity_threshold', 0.3)
        self.enable_reranking = retrieval_config.get('enable_reranking', True)
        self.enable_language_filter = retrieval_config.get('enable_language_filter', True)
        
        # Supported languages
        self.supported_languages = self.config.get('languages', {}).get('supported', ['ar', 'fr', 'en'])
    
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        language_filter: Optional[str] = None,
        rerank: Optional[bool] = None
    ) -> RetrievalResponse:
        """
        Retrieve relevant chunks for a query.
        
        Args:
            query: Search query text
            top_k: Number of results to return (default from config)
            filters: Additional metadata filters
            language_filter: Filter by specific language
            rerank: Whether to apply reranking (default from config)
            
        Returns:
            RetrievalResponse with ranked results
        """
        top_k = top_k or self.top_k
        rerank = rerank if rerank is not None else self.enable_reranking
        filters = filters or {}
        
        # Validate input
        if not query or not query.strip():
            logger.warning("Empty query received")
            return RetrievalResponse(
                query=query or "",
                query_language=None,
                results=[],
                total_searched=0,
                filters_applied=filters,
            )
        
        # Detect query language
        try:
            query_language = self._detect_language(query)
            logger.debug(f"Query language detected: {query_language}")
        except Exception as e:
            logger.warning(f"Language detection failed: {e}")
            query_language = None
        
        # Apply language filter if enabled
        if self.enable_language_filter and language_filter:
            filters['language'] = language_filter
        
        # Get more results if reranking
        search_k = self.rerank_top_k if rerank else top_k
        
        try:
            with Timer(f"Retrieving top-{search_k} results", logger):
                # Generate query embedding
                query_embedding = self.embedder.embed_text(query)
                
                if query_embedding is None:
                    logger.error("Failed to generate query embedding")
                    raise ValueError("Failed to generate query embedding")
                
                # Search vector store
                raw_results = self.vector_store.search(
                    query_embedding=query_embedding,
                    top_k=search_k,
                    filters=filters if filters else None,
                )
        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            return RetrievalResponse(
                query=query,
                query_language=query_language,
                results=[],
                total_searched=0,
                filters_applied=filters,
            )
        
        # Convert to RetrievalResult objects
        results = []
        for r in raw_results:
            try:
                results.append(RetrievalResult(
                    chunk_id=r.get('chunk_id', 'unknown'),
                    content=r.get('content', ''),
                    similarity=r.get('similarity', 0.0),
                    metadata=r.get('metadata', {}),
                ))
            except Exception as e:
                logger.warning(f"Failed to process result: {e}")
                continue
        
        # Filter by similarity threshold
        results = [r for r in results if r.similarity >= self.similarity_threshold]
        
        # Apply reranking if enabled
        if rerank and len(results) > top_k:
            try:
                results = self._rerank_results(query, results, query_language)
            except Exception as e:
                logger.warning(f"Reranking failed, using original order: {e}")
        
        # Limit to top_k
        results = results[:top_k]
        
        return RetrievalResponse(
            query=query,
            query_language=query_language,
            results=results,
            total_searched=self.vector_store.get_stats().get('total_chunks', 0),
            filters_applied=filters,
        )
    
    def _detect_language(self, text: str) -> Optional[str]:
        """Detect the language of the text."""
        try:
            detected = detect(text)
            
            # Map to supported languages
            lang_map = {
                'ar': 'ar',
                'fr': 'fr',
                'en': 'en',
            }
            
            return lang_map.get(detected, detected)
            
        except LangDetectException:
            return None
    
    def _rerank_results(
        self,
        query: str,
        results: List[RetrievalResult],
        query_language: Optional[str]
    ) -> List[RetrievalResult]:
        """
        Rerank results for better relevance.
        
        Combines:
        - Original similarity score
        - Language match bonus
        - Content length penalty (prefer informative chunks)
        """
        for result in results:
            score = result.similarity
            
            # Language match bonus
            if query_language and result.metadata.get('language') == query_language:
                score += 0.1  # 10% bonus for language match
            
            # Content quality factors
            content_length = len(result.content)
            if 200 < content_length < 1500:  # Prefer medium-length chunks
                score += 0.05
            
            # Key entity bonus (if contains important terms)
            key_terms = ['bouazizi', 'revolution', 'tunisia', 'ثورة', 'révolution']
            for term in key_terms:
                if term.lower() in result.content.lower():
                    score += 0.02
            
            result.rerank_score = min(score, 1.0)  # Cap at 1.0
        
        # Sort by rerank score
        results.sort(key=lambda x: x.rerank_score or x.similarity, reverse=True)
        
        return results
    
    def retrieve_by_similarity(
        self,
        reference_chunk_id: str,
        top_k: int = 5
    ) -> List[RetrievalResult]:
        """
        Find chunks similar to a reference chunk.
        Useful for "more like this" functionality.
        
        Args:
            reference_chunk_id: ID of the reference chunk
            top_k: Number of similar chunks to return
            
        Returns:
            List of similar chunks (excluding the reference)
        """
        # Get reference chunk embedding
        ref_chunk = self.vector_store.get_by_id(reference_chunk_id)
        
        if not ref_chunk or not ref_chunk.get('embedding'):
            logger.warning(f"Reference chunk not found: {reference_chunk_id}")
            return []
        
        # Search using the reference embedding
        ref_embedding = np.array(ref_chunk['embedding'])
        
        raw_results = self.vector_store.search(
            query_embedding=ref_embedding,
            top_k=top_k + 1,  # +1 to account for self-match
        )
        
        # Filter out the reference chunk itself
        results = [
            RetrievalResult(
                chunk_id=r['chunk_id'],
                content=r['content'],
                similarity=r['similarity'],
                metadata=r['metadata'],
            )
            for r in raw_results
            if r['chunk_id'] != reference_chunk_id
        ]
        
        return results[:top_k]
    
    def multi_query_retrieve(
        self,
        queries: List[str],
        top_k: int = 5,
        dedup: bool = True
    ) -> RetrievalResponse:
        """
        Retrieve using multiple query variations.
        Useful for query expansion or handling ambiguous queries.
        
        Args:
            queries: List of query variations
            top_k: Total number of results to return
            dedup: Whether to remove duplicate results
            
        Returns:
            Combined retrieval response
        """
        all_results = []
        seen_chunks = set()
        
        for query in queries:
            response = self.retrieve(query, top_k=top_k)
            
            for result in response.results:
                if dedup and result.chunk_id in seen_chunks:
                    continue
                    
                all_results.append(result)
                seen_chunks.add(result.chunk_id)
        
        # Sort by similarity and take top_k
        all_results.sort(key=lambda x: x.similarity, reverse=True)
        all_results = all_results[:top_k]
        
        return RetrievalResponse(
            query=" | ".join(queries),
            query_language=None,
            results=all_results,
            total_searched=self.vector_store.get_stats().get('total_chunks', 0),
            filters_applied={'multi_query': True},
        )


def create_retriever(config: Optional[Dict[str, Any]] = None) -> Tuple[Retriever, EmbeddingGenerator, ChromaDBStore]:
    """
    Convenience function to create a complete retrieval system.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Tuple of (Retriever, EmbeddingGenerator, ChromaDBStore)
    """
    config = config or {}
    
    embedder = EmbeddingGenerator(config)
    vector_store = ChromaDBStore(config)
    retriever = Retriever(embedder, vector_store, config)
    
    return retriever, embedder, vector_store


if __name__ == "__main__":
    # Test retrieval (requires populated vector store)
    from src.utils.config import load_config
    
    try:
        config = load_config()
    except:
        config = {}
    
    retriever, embedder, store = create_retriever(config)
    
    # Check if store has data
    stats = store.get_stats()
    print(f"Vector store stats: {stats}")
    
    if stats.get('total_chunks', 0) > 0:
        # Test retrieval
        test_queries = [
            "When did the Tunisian Revolution start?",
            "Who was Mohamed Bouazizi?",
            "متى بدأت الثورة التونسية؟",
            "Quand la révolution tunisienne a-t-elle commencé?",
        ]
        
        for query in test_queries:
            print(f"\n{'='*60}")
            print(f"Query: {query}")
            
            response = retriever.retrieve(query, top_k=3)
            
            print(f"Language: {response.query_language}")
            print(f"Results: {len(response.results)}")
            
            for i, result in enumerate(response.results):
                print(f"\n  [{i+1}] Similarity: {result.similarity:.3f}")
                print(f"      Content: {result.content[:100]}...")
    else:
        print("No data in vector store. Run build_vector_db.py first.")
