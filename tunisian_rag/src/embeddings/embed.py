"""
Embedding module - converts text to vectors using sentence-transformers.
Uses multilingual model that supports Arabic, French, and English.
"""

import os
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
import numpy as np
import hashlib
import json

# Torch and transformers
import torch
from sentence_transformers import SentenceTransformer

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.utils.logger import get_logger, Timer

logger = get_logger("embeddings")


class EmbeddingGenerator:
    """
    Generates vector embeddings for text using sentence-transformers.
    Optimized for multilingual content (Arabic, French, English).
    """
    
    # Default model - excellent for multilingual content
    DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        
        # Get embedding config
        embed_config = self.config.get('embeddings', {})
        self.model_name = embed_config.get('model_name', self.DEFAULT_MODEL)
        self.dimension = embed_config.get('dimension', 384)
        self.batch_size = embed_config.get('batch_size', 32)
        self.normalize = embed_config.get('normalize', True)
        
        # Device configuration
        device_str = embed_config.get('device', 'cuda')
        if device_str == 'cuda' and torch.cuda.is_available():
            self.device = torch.device('cuda')
            logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            self.device = torch.device('cpu')
            logger.info("Using CPU for embeddings")
        
        # Caching
        self.cache_enabled = self.config.get('performance', {}).get('cache_embeddings', True)
        self._cache: Dict[str, np.ndarray] = {}
        
        # Load model
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the sentence transformer model."""
        with Timer("Loading embedding model", logger):
            try:
                self.model = SentenceTransformer(
                    self.model_name,
                    device=str(self.device)
                )
                
                # Get actual embedding dimension
                test_embedding = self.model.encode("test", convert_to_numpy=True)
                self.dimension = len(test_embedding)
                
                logger.info(f"Loaded model: {self.model_name}")
                logger.info(f"Embedding dimension: {self.dimension}")
                
            except Exception as e:
                logger.error(f"Failed to load model {self.model_name}: {e}")
                raise
    
    def _get_cache_key(self, text: str) -> str:
        """Generate a cache key for text."""
        return hashlib.md5(text.encode('utf-8')).hexdigest()
    
    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            Numpy array of embedding
        """
        # Check cache
        if self.cache_enabled:
            cache_key = self._get_cache_key(text)
            if cache_key in self._cache:
                return self._cache[cache_key]
        
        # Generate embedding
        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )
        
        # Cache result
        if self.cache_enabled:
            self._cache[cache_key] = embedding
        
        return embedding
    
    def embed_texts(
        self,
        texts: List[str],
        show_progress: bool = True
    ) -> np.ndarray:
        """
        Generate embeddings for multiple texts with batching.
        
        Args:
            texts: List of texts to embed
            show_progress: Whether to show progress bar
            
        Returns:
            Numpy array of shape (n_texts, dimension)
        """
        if not texts:
            return np.array([])
        
        # Check cache for each text
        embeddings = []
        texts_to_embed = []
        text_indices = []
        
        for i, text in enumerate(texts):
            if self.cache_enabled:
                cache_key = self._get_cache_key(text)
                if cache_key in self._cache:
                    embeddings.append((i, self._cache[cache_key]))
                    continue
            
            texts_to_embed.append(text)
            text_indices.append(i)
        
        # Generate embeddings for uncached texts
        if texts_to_embed:
            with Timer(f"Embedding {len(texts_to_embed)} texts", logger):
                new_embeddings = self.model.encode(
                    texts_to_embed,
                    batch_size=self.batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=self.normalize,
                    show_progress_bar=show_progress,
                )
                
                # Cache and add to results
                for idx, text, emb in zip(text_indices, texts_to_embed, new_embeddings):
                    if self.cache_enabled:
                        cache_key = self._get_cache_key(text)
                        self._cache[cache_key] = emb
                    embeddings.append((idx, emb))
        
        # Sort by original index and extract embeddings
        embeddings.sort(key=lambda x: x[0])
        result = np.array([emb for _, emb in embeddings])
        
        return result
    
    def embed_chunks(
        self,
        chunks: List[Any],  # List of Chunk objects
        show_progress: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Generate embeddings for chunk objects.
        
        Args:
            chunks: List of Chunk objects
            show_progress: Whether to show progress bar
            
        Returns:
            List of dicts with chunk_id and embedding
        """
        if not chunks:
            return []
        
        # Extract text content
        texts = [chunk.content for chunk in chunks]
        
        # Generate embeddings
        embeddings = self.embed_texts(texts, show_progress)
        
        # Package results
        results = []
        for chunk, embedding in zip(chunks, embeddings):
            results.append({
                'chunk_id': chunk.chunk_id,
                'embedding': embedding,
                'metadata': chunk.metadata,
            })
        
        return results
    
    def similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """
        Calculate cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding
            embedding2: Second embedding
            
        Returns:
            Cosine similarity score (0-1 if normalized)
        """
        if self.normalize:
            # For normalized vectors, dot product = cosine similarity
            return float(np.dot(embedding1, embedding2))
        else:
            # Calculate cosine similarity
            norm1 = np.linalg.norm(embedding1)
            norm2 = np.linalg.norm(embedding2)
            if norm1 == 0 or norm2 == 0:
                return 0.0
            return float(np.dot(embedding1, embedding2) / (norm1 * norm2))
    
    def clear_cache(self):
        """Clear the embedding cache."""
        self._cache.clear()
        logger.info("Embedding cache cleared")
    
    def get_cache_stats(self) -> Dict[str, int]:
        """Get cache statistics."""
        return {
            'cached_items': len(self._cache),
            'cache_enabled': self.cache_enabled,
        }
    
    @property
    def embedding_dimension(self) -> int:
        """Return the embedding dimension."""
        return self.dimension


def create_embeddings(
    chunks: List[Any],
    config: Optional[Dict[str, Any]] = None,
    show_progress: bool = True
) -> tuple[List[np.ndarray], EmbeddingGenerator]:
    """
    Convenience function to create embeddings for chunks.
    
    Args:
        chunks: List of Chunk objects
        config: Configuration dictionary
        show_progress: Whether to show progress bar
        
    Returns:
        Tuple of (list of embeddings, embedding generator)
    """
    generator = EmbeddingGenerator(config)
    
    texts = [chunk.content for chunk in chunks]
    embeddings = generator.embed_texts(texts, show_progress)
    
    logger.info(f"Generated {len(embeddings)} embeddings of dimension {generator.dimension}")
    
    return list(embeddings), generator


if __name__ == "__main__":
    # Test embedding generation
    
    test_texts = [
        "The Tunisian Revolution began in December 2010.",
        "Mohamed Bouazizi's self-immolation sparked protests.",
        "La révolution tunisienne a commencé en décembre 2010.",
        "الثورة التونسية بدأت في ديسمبر 2010",
        "Ben Ali fled Tunisia on January 14, 2011.",
    ]
    
    generator = EmbeddingGenerator()
    
    print(f"Model: {generator.model_name}")
    print(f"Device: {generator.device}")
    print(f"Dimension: {generator.dimension}")
    
    # Generate embeddings
    embeddings = generator.embed_texts(test_texts)
    
    print(f"\nGenerated {len(embeddings)} embeddings")
    print(f"Shape: {embeddings.shape}")
    
    # Test similarity
    print("\nSimilarity matrix:")
    for i, text_i in enumerate(test_texts):
        similarities = []
        for j, text_j in enumerate(test_texts):
            sim = generator.similarity(embeddings[i], embeddings[j])
            similarities.append(f"{sim:.3f}")
        print(f"  {i}: {' '.join(similarities)} | {text_i[:40]}...")
