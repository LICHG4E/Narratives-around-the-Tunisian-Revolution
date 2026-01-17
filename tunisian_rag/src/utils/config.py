"""
=============================================================================
Tunisian Heritage RAG System - Configuration Loader
=============================================================================
Loads and validates configuration from YAML files.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional
import yaml


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to config file. If None, uses default location.
        
    Returns:
        Configuration dictionary
    """
    if config_path is None:
        # Default config path relative to this file
        config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
    else:
        config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # Resolve relative paths
    config = _resolve_paths(config, config_path.parent.parent)
    
    return config


def _resolve_paths(config: Dict[str, Any], base_path: Path) -> Dict[str, Any]:
    """Resolve relative paths in configuration to absolute paths."""
    
    path_keys = [
        ('data', 'raw_data_path'),
        ('data', 'processed_data_path'),
        ('data', 'vector_db_path'),
        ('vectordb', 'persist_directory'),
        ('logging', 'file'),
    ]
    
    for keys in path_keys:
        try:
            # Navigate to the nested key
            obj = config
            for key in keys[:-1]:
                obj = obj.get(key, {})
            
            if keys[-1] in obj:
                path = obj[keys[-1]]
                if path and not os.path.isabs(path):
                    obj[keys[-1]] = str(base_path / path)
        except (KeyError, TypeError):
            pass
    
    return config


def get_default_config() -> Dict[str, Any]:
    """Get default configuration without loading from file."""
    return {
        'data': {
            'raw_data_path': './revolution_data',
            'processed_data_path': './outputs/processed',
            'vector_db_path': './outputs/vector_db',
        },
        'embeddings': {
            'model_name': 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
            'dimension': 384,
            'batch_size': 32,
            'device': 'cpu',
            'normalize': True,
        },
        'chunking': {
            'strategy': 'semantic',
            'chunk_size': 512,
            'chunk_overlap': 50,
            'min_chunk_size': 100,
            'max_chunk_size': 1000,
        },
        'vectordb': {
            'type': 'chromadb',
            'collection_name': 'tunisian_revolution',
            'distance_metric': 'cosine',
            'persist_directory': './outputs/vector_db',
        },
        'retrieval': {
            'top_k': 5,
            'rerank_top_k': 10,
            'similarity_threshold': 0.3,
            'enable_reranking': True,
            'enable_language_filter': True,
        },
        'llm': {
            'provider': 'ollama',
            'model_name': 'phi3:mini',
            'base_url': 'http://localhost:11434',
            'temperature': 0.3,
            'max_tokens': 1024,
            'context_window': 4096,
        },
        'languages': {
            'supported': ['ar', 'fr', 'en'],
            'default': 'en',
            'detection_enabled': True,
        },
        'logging': {
            'level': 'INFO',
            'file': None,
            'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        },
        'performance': {
            'use_gpu': False,
            'batch_processing': True,
            'cache_embeddings': True,
            'max_workers': 4,
        },
    }
