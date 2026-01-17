"""
ChromaDB vector store - stores and searches document embeddings.
"""

import os
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
import numpy as np
import json

# ChromaDB
import chromadb
from chromadb.config import Settings

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.utils.logger import get_logger, Timer
from src.data.chunking import Chunk

logger = get_logger("vectordb")


class ChromaDBStore:
    """
    Vector database using ChromaDB for local storage.
    Supports persistence, metadata filtering, and batch operations.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        
        # Get vectordb config
        db_config = self.config.get('vectordb', {})
        self.collection_name = db_config.get('collection_name', 'tunisian_revolution')
        self.persist_directory = db_config.get('persist_directory', './outputs/vector_db')
        self.distance_metric = db_config.get('distance_metric', 'cosine')
        
        # Ensure persist directory exists
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
        
        # Initialize ChromaDB client
        self.client = None
        self.collection = None
        self._init_client()
    
    def _init_client(self):
        """Initialize ChromaDB client with persistence."""
        max_retries = 3
        
        for attempt in range(max_retries):
            try:
                with Timer("Initializing ChromaDB", logger):
                    # Create persistent client
                    self.client = chromadb.PersistentClient(
                        path=self.persist_directory,
                        settings=Settings(
                            anonymized_telemetry=False,
                            allow_reset=True,
                        )
                    )
                    
                    # Get or create collection
                    self.collection = self.client.get_or_create_collection(
                        name=self.collection_name,
                        metadata={
                            "hnsw:space": self.distance_metric,
                            "description": "Tunisian Revolution Heritage Documents"
                        }
                    )
                    
                    logger.info(f"ChromaDB initialized at {self.persist_directory}")
                    logger.info(f"Collection '{self.collection_name}' has {self.collection.count()} items")
                    return  # Success
                    
            except Exception as e:
                logger.warning(f"ChromaDB initialization attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    import time
                    time.sleep(1)  # Wait before retry
                else:
                    logger.error(f"Failed to initialize ChromaDB after {max_retries} attempts")
                    raise RuntimeError(f"ChromaDB initialization failed: {e}") from e
    
    def add_chunks(
        self,
        chunks: List[Chunk],
        embeddings: List[np.ndarray],
        batch_size: int = 100
    ) -> int:
        """
        Add chunks with embeddings to the vector database.
        
        Args:
            chunks: List of Chunk objects
            embeddings: Corresponding embeddings
            batch_size: Number of items to add per batch
            
        Returns:
            Number of chunks added
        """
        if len(chunks) != len(embeddings):
            raise ValueError(f"Number of chunks ({len(chunks)}) must match number of embeddings ({len(embeddings)})")
        
        if not chunks:
            logger.warning("No chunks to add")
            return 0
        
        # Validate embeddings
        embedding_dim = len(embeddings[0]) if embeddings else 0
        for i, emb in enumerate(embeddings):
            if len(emb) != embedding_dim:
                raise ValueError(f"Embedding {i} has wrong dimension: {len(emb)} vs expected {embedding_dim}")
        
        total_added = 0
        errors = []
        
        with Timer(f"Adding {len(chunks)} chunks to ChromaDB", logger):
            # Process in batches
            for i in range(0, len(chunks), batch_size):
                batch_chunks = chunks[i:i + batch_size]
                batch_embeddings = embeddings[i:i + batch_size]
                
                # Prepare data for ChromaDB
                ids = [chunk.chunk_id for chunk in batch_chunks]
                documents = [chunk.content for chunk in batch_chunks]
                
                # Convert embeddings to list format
                embedding_lists = [emb.tolist() for emb in batch_embeddings]
                
                # Prepare metadata (must be flat dict with string/int/float/bool values)
                metadatas = []
                for chunk in batch_chunks:
                    meta = {
                        'doc_id': chunk.doc_id,
                        'chunk_index': chunk.chunk_index,
                        'start_char': chunk.start_char,
                        'end_char': chunk.end_char,
                        'token_count': chunk.token_count,
                    }
                    
                    # Add chunk metadata (flatten if needed)
                    for key, value in chunk.metadata.items():
                        if isinstance(value, (str, int, float, bool)):
                            meta[key] = value
                        elif isinstance(value, list):
                            meta[key] = json.dumps(value)
                        elif value is None:
                            meta[key] = ""
                        else:
                            meta[key] = str(value)
                    
                    metadatas.append(meta)
                
                # Add to collection (upsert to handle duplicates)
                try:
                    self.collection.upsert(
                        ids=ids,
                        embeddings=embedding_lists,
                        documents=documents,
                        metadatas=metadatas,
                    )
                    total_added += len(batch_chunks)
                    
                except Exception as e:
                    logger.error(f"Error adding batch {i//batch_size}: {e}")
                    continue
        
        logger.info(f"Added {total_added} chunks. Total in collection: {self.collection.count()}")
        return total_added
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        include_embeddings: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Search for similar chunks using vector similarity.
        
        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            filters: Optional metadata filters
            include_embeddings: Whether to include embeddings in results
            
        Returns:
            List of search results with content, metadata, and scores
        """
        # Build where clause for filters
        where_clause = None
        if filters:
            where_clause = self._build_where_clause(filters)
        
        # Prepare include list
        include = ["documents", "metadatas", "distances"]
        if include_embeddings:
            include.append("embeddings")
        
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k,
                where=where_clause,
                include=include,
            )
            
        except Exception as e:
            logger.error(f"Search error: {e}")
            return []
        
        # Format results
        formatted_results = []
        
        if results['ids'] and results['ids'][0]:
            for i, chunk_id in enumerate(results['ids'][0]):
                result = {
                    'chunk_id': chunk_id,
                    'content': results['documents'][0][i] if results['documents'] else "",
                    'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                    'distance': results['distances'][0][i] if results['distances'] else 0.0,
                    'similarity': 1 - results['distances'][0][i] if results['distances'] else 1.0,
                }
                
                if include_embeddings and results.get('embeddings'):
                    result['embedding'] = results['embeddings'][0][i]
                
                formatted_results.append(result)
        
        return formatted_results
    
    def _build_where_clause(self, filters: Dict[str, Any]) -> Dict[str, Any]:
        """Build ChromaDB where clause from filters."""
        conditions = []
        
        for key, value in filters.items():
            if isinstance(value, list):
                # OR condition for list values
                conditions.append({key: {"$in": value}})
            elif isinstance(value, dict):
                # Advanced filter (e.g., {"$gt": 10})
                conditions.append({key: value})
            else:
                # Simple equality
                conditions.append({key: value})
        
        if len(conditions) == 1:
            return conditions[0]
        elif len(conditions) > 1:
            return {"$and": conditions}
        else:
            return None
    
    def get_by_id(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        """Get a specific chunk by ID."""
        try:
            results = self.collection.get(
                ids=[chunk_id],
                include=["documents", "metadatas", "embeddings"]
            )
            
            if results['ids']:
                return {
                    'chunk_id': results['ids'][0],
                    'content': results['documents'][0] if results['documents'] else "",
                    'metadata': results['metadatas'][0] if results['metadatas'] else {},
                    'embedding': results['embeddings'][0] if results['embeddings'] else None,
                }
            
        except Exception as e:
            logger.error(f"Error getting chunk {chunk_id}: {e}")
        
        return None
    
    def get_by_doc_id(self, doc_id: str) -> List[Dict[str, Any]]:
        """Get all chunks belonging to a document."""
        try:
            results = self.collection.get(
                where={"doc_id": doc_id},
                include=["documents", "metadatas"]
            )
            
            chunks = []
            for i, chunk_id in enumerate(results['ids']):
                chunks.append({
                    'chunk_id': chunk_id,
                    'content': results['documents'][i] if results['documents'] else "",
                    'metadata': results['metadatas'][i] if results['metadatas'] else {},
                })
            
            return chunks
            
        except Exception as e:
            logger.error(f"Error getting chunks for doc {doc_id}: {e}")
            return []
    
    def delete_by_doc_id(self, doc_id: str) -> int:
        """Delete all chunks belonging to a document."""
        try:
            # Get chunk IDs first
            results = self.collection.get(
                where={"doc_id": doc_id},
                include=[]
            )
            
            if results['ids']:
                self.collection.delete(ids=results['ids'])
                logger.info(f"Deleted {len(results['ids'])} chunks for doc {doc_id}")
                return len(results['ids'])
            
            return 0
            
        except Exception as e:
            logger.error(f"Error deleting chunks for doc {doc_id}: {e}")
            return 0
    
    def clear_collection(self) -> bool:
        """Clear all data from the collection."""
        try:
            # Delete and recreate collection
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={
                    "hnsw:space": self.distance_metric,
                    "description": "Tunisian Revolution Heritage Documents"
                }
            )
            logger.info(f"Collection '{self.collection_name}' cleared")
            return True
            
        except Exception as e:
            logger.error(f"Error clearing collection: {e}")
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get collection statistics."""
        try:
            count = self.collection.count()
            
            # Get sample to analyze metadata
            sample = self.collection.peek(limit=100)
            
            # Count by language if available
            languages = {}
            if sample['metadatas']:
                for meta in sample['metadatas']:
                    lang = meta.get('language', 'unknown')
                    languages[lang] = languages.get(lang, 0) + 1
            
            return {
                'total_chunks': count,
                'collection_name': self.collection_name,
                'persist_directory': self.persist_directory,
                'distance_metric': self.distance_metric,
                'sample_languages': languages,
            }
            
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            return {}
    
    def list_all_doc_ids(self) -> List[str]:
        """Get list of all unique document IDs."""
        try:
            # Get all metadata
            results = self.collection.get(include=["metadatas"])
            
            doc_ids = set()
            for meta in results['metadatas']:
                if 'doc_id' in meta:
                    doc_ids.add(meta['doc_id'])
            
            return list(doc_ids)
            
        except Exception as e:
            logger.error(f"Error listing doc IDs: {e}")
            return []


if __name__ == "__main__":
    # Test ChromaDB store
    import numpy as np
    
    config = {
        'vectordb': {
            'collection_name': 'test_collection',
            'persist_directory': './test_vector_db',
            'distance_metric': 'cosine',
        }
    }
    
    store = ChromaDBStore(config)
    
    # Clear for clean test
    store.clear_collection()
    
    # Create test chunks
    from src.data.chunking import Chunk
    
    test_chunks = [
        Chunk(
            chunk_id="test_1",
            content="The Tunisian Revolution began in December 2010.",
            doc_id="doc1",
            chunk_index=0,
            start_char=0,
            end_char=50,
            token_count=10,
            metadata={'language': 'en', 'source': 'wikipedia'}
        ),
        Chunk(
            chunk_id="test_2",
            content="Mohamed Bouazizi sparked the revolution.",
            doc_id="doc1",
            chunk_index=1,
            start_char=50,
            end_char=100,
            token_count=8,
            metadata={'language': 'en', 'source': 'wikipedia'}
        ),
    ]
    
    # Create dummy embeddings
    embeddings = [np.random.rand(384).astype(np.float32) for _ in test_chunks]
    
    # Add chunks
    store.add_chunks(test_chunks, embeddings)
    
    # Test search
    query_embedding = np.random.rand(384).astype(np.float32)
    results = store.search(query_embedding, top_k=2)
    
    print(f"\nSearch results: {len(results)}")
    for r in results:
        print(f"  - {r['chunk_id']}: {r['content'][:50]}... (sim: {r['similarity']:.3f})")
    
    # Get stats
    stats = store.get_stats()
    print(f"\nStats: {stats}")
    
    # Cleanup
    import shutil
    shutil.rmtree('./test_vector_db', ignore_errors=True)
