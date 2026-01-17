#!/usr/bin/env python
"""
Build vector database from documents.

Usage:
    python build_vector_db.py
    python build_vector_db.py --data-path ../revolution_data --clear
"""

import os
import sys
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.config import load_config, get_default_config
from src.utils.logger import get_logger, setup_logging, Timer
from src.data.ingestion import DocumentLoader, load_all_documents
from src.data.preprocessing import TextPreprocessor
from src.data.chunking import TextChunker, chunk_documents
from src.embeddings.embed import EmbeddingGenerator
from src.vectordb.chromadb_store import ChromaDBStore


def build_vector_db(
    data_path: str,
    config: dict,
    clear_existing: bool = False,
    verbose: bool = True
) -> dict:
    """
    Build the vector database from source documents.
    
    Args:
        data_path: Path to document directory
        config: Configuration dictionary
        clear_existing: Whether to clear existing data
        verbose: Enable verbose output
        
    Returns:
        Dictionary with build statistics
    """
    logger = get_logger("build")
    stats = {
        'documents_loaded': 0,
        'documents_failed': 0,
        'chunks_created': 0,
        'embeddings_generated': 0,
        'chunks_stored': 0,
    }
    
    # Initialize components
    logger.info("="*60)
    logger.info("BUILDING VECTOR DATABASE")
    logger.info("="*60)
    
    # Step 1: Load documents
    logger.info("\n[1/5] Loading documents...")
    loader = DocumentLoader(config)
    documents = list(loader.load_directory(data_path))
    
    loader_stats = loader.get_stats()
    stats['documents_loaded'] = loader_stats['loaded']
    stats['documents_failed'] = loader_stats['failed']
    
    logger.info(f"  Loaded: {stats['documents_loaded']} documents")
    logger.info(f"  Failed: {stats['documents_failed']} documents")
    
    if not documents:
        logger.error("No documents loaded! Check data path.")
        return stats
    
    # Step 2: Preprocess documents
    logger.info("\n[2/5] Preprocessing documents...")
    preprocessor = TextPreprocessor(config)
    
    for doc in documents:
        doc.content = preprocessor.preprocess(doc.content, doc.language)
        # Extract additional metadata
        extracted_meta = preprocessor.extract_metadata_from_text(doc.content)
        doc.metadata.update(extracted_meta)
    
    logger.info(f"  Preprocessed {len(documents)} documents")
    
    # Show language distribution
    lang_counts = {}
    for doc in documents:
        lang = doc.language or 'unknown'
        lang_counts[lang] = lang_counts.get(lang, 0) + 1
    logger.info(f"  Languages: {lang_counts}")
    
    # Step 3: Chunk documents
    logger.info("\n[3/5] Chunking documents...")
    chunker = TextChunker(config)
    all_chunks = []
    
    for doc in documents:
        doc_metadata = {
            'source_path': doc.source_path,
            'language': doc.language,
            'title': doc.title,
            'file_type': doc.file_type,
        }
        doc_metadata.update(doc.metadata)
        
        chunks = chunker.chunk_document(
            content=doc.content,
            doc_id=doc.doc_id,
            metadata=doc_metadata,
        )
        all_chunks.extend(chunks)
    
    stats['chunks_created'] = len(all_chunks)
    logger.info(f"  Created {len(all_chunks)} chunks")
    
    # Show chunk stats
    if all_chunks:
        avg_tokens = sum(c.token_count for c in all_chunks) / len(all_chunks)
        logger.info(f"  Average chunk size: {avg_tokens:.0f} tokens")
    
    # Step 4: Generate embeddings
    logger.info("\n[4/5] Generating embeddings...")
    embedder = EmbeddingGenerator(config)
    
    texts = [chunk.content for chunk in all_chunks]
    embeddings = embedder.embed_texts(texts, show_progress=verbose)
    
    stats['embeddings_generated'] = len(embeddings)
    logger.info(f"  Generated {len(embeddings)} embeddings")
    logger.info(f"  Embedding dimension: {embedder.dimension}")
    
    # Step 5: Store in vector database
    logger.info("\n[5/5] Storing in vector database...")
    vector_store = ChromaDBStore(config)
    
    if clear_existing:
        logger.info("  Clearing existing data...")
        vector_store.clear_collection()
    
    stored = vector_store.add_chunks(all_chunks, list(embeddings))
    stats['chunks_stored'] = stored
    
    logger.info(f"  Stored {stored} chunks")
    
    # Final stats
    final_stats = vector_store.get_stats()
    logger.info("\n" + "="*60)
    logger.info("BUILD COMPLETE")
    logger.info("="*60)
    logger.info(f"Total chunks in database: {final_stats['total_chunks']}")
    logger.info(f"Collection: {final_stats['collection_name']}")
    logger.info(f"Location: {final_stats['persist_directory']}")
    
    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Build vector database for Tunisian Heritage RAG system"
    )
    parser.add_argument(
        '--data-path',
        type=str,
        default=None,
        help='Path to document directory (default: from config)'
    )
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to configuration file'
    )
    parser.add_argument(
        '--clear',
        action='store_true',
        help='Clear existing data before building'
    )
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Reduce output verbosity'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    try:
        if args.config:
            config = load_config(args.config)
        else:
            config = load_config()
    except FileNotFoundError:
        print("Config file not found, using defaults...")
        config = get_default_config()
    
    # Setup logging
    setup_logging(config)
    
    # Determine data path
    if args.data_path:
        data_path = args.data_path
    else:
        data_path = config.get('data', {}).get('raw_data_path', '../revolution_data')
    
    # Resolve relative path
    if not os.path.isabs(data_path):
        data_path = os.path.join(project_root, data_path)
    
    # Check if data path exists
    if not os.path.exists(data_path):
        print(f"Error: Data path not found: {data_path}")
        print("Please specify a valid path with --data-path")
        sys.exit(1)
    
    print(f"Data path: {data_path}")
    print(f"Clear existing: {args.clear}")
    print()
    
    # Build the database
    with Timer("Total build time"):
        stats = build_vector_db(
            data_path=data_path,
            config=config,
            clear_existing=args.clear,
            verbose=not args.quiet,
        )
    
    # Print summary
    print("\n" + "="*60)
    print("BUILD SUMMARY")
    print("="*60)
    for key, value in stats.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
