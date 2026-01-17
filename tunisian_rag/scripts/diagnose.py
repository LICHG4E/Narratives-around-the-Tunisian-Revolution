#!/usr/bin/env python
"""
=============================================================================
Tunisian Heritage RAG System - Diagnostics Tool
=============================================================================
System health checks, performance diagnostics, and troubleshooting.

Usage:
    python diagnose.py                  # Full diagnostic report
    python diagnose.py --component vectordb  # Check specific component
    python diagnose.py --test-query "sample question"  # Test with a query
    python diagnose.py --export report.json  # Export diagnostics
"""

import os
import sys
import argparse
import json
import time
from pathlib import Path
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def check_dependencies():
    """Check if all required dependencies are installed."""
    print("\n📦 Checking Dependencies...")
    dependencies = {
        'chromadb': 'Vector database',
        'sentence_transformers': 'Embeddings',
        'requests': 'HTTP client (for Ollama)',
        'yaml': 'Configuration parsing',
        'numpy': 'Numerical operations',
        'langdetect': 'Language detection',
        'nltk': 'Text processing',
        'chardet': 'Encoding detection',
    }
    
    results = {}
    for module, description in dependencies.items():
        try:
            pkg = module.replace('yaml', 'pyyaml')  # PyYAML package name
            __import__(module)
            results[module] = {'status': 'OK', 'description': description}
            print(f"  ✅ {module}: {description}")
        except ImportError:
            results[module] = {'status': 'MISSING', 'description': description}
            print(f"  ❌ {module}: {description} (MISSING)")
    
    return results


def check_config():
    """Check configuration file."""
    print("\n⚙️ Checking Configuration...")
    
    config_path = project_root / 'config' / 'config.yaml'
    
    if not config_path.exists():
        print(f"  ❌ Configuration file not found: {config_path}")
        return {'status': 'MISSING', 'path': str(config_path)}
    
    try:
        from src.utils.config import load_config
        config = load_config(str(config_path))
        
        # Check required sections
        required_sections = ['data', 'embeddings', 'chunking', 'vectordb', 'retrieval', 'llm']
        missing = [s for s in required_sections if s not in config]
        
        if missing:
            print(f"  ⚠️ Missing sections: {missing}")
            return {'status': 'INCOMPLETE', 'missing_sections': missing}
        
        print(f"  ✅ Configuration valid")
        return {'status': 'OK', 'sections': list(config.keys())}
        
    except Exception as e:
        print(f"  ❌ Configuration error: {e}")
        return {'status': 'ERROR', 'error': str(e)}


def check_data_directory():
    """Check source data directory."""
    print("\n📁 Checking Data Directory...")
    
    try:
        from src.utils.config import load_config
        config = load_config()
        data_path = Path(config.get('data', {}).get('source_path', 'revolution_data'))
        
        if not data_path.is_absolute():
            data_path = project_root / data_path
        
        if not data_path.exists():
            print(f"  ❌ Data directory not found: {data_path}")
            return {'status': 'MISSING', 'path': str(data_path)}
        
        # Count files by extension
        files = list(data_path.glob('*'))
        extensions = {}
        for f in files:
            ext = f.suffix.lower() or '.none'
            extensions[ext] = extensions.get(ext, 0) + 1
        
        print(f"  ✅ Found {len(files)} files")
        for ext, count in extensions.items():
            print(f"     {ext}: {count} files")
        
        return {
            'status': 'OK',
            'path': str(data_path),
            'file_count': len(files),
            'extensions': extensions
        }
        
    except Exception as e:
        print(f"  ❌ Error checking data: {e}")
        return {'status': 'ERROR', 'error': str(e)}


def check_vectordb():
    """Check vector database status."""
    print("\n🗄️ Checking Vector Database...")
    
    try:
        from src.vectordb.chromadb_store import ChromaDBStore
        
        store = ChromaDBStore()
        stats = store.get_stats()
        
        print(f"  ✅ Database connected")
        print(f"     Collection: {stats.get('collection_name', 'unknown')}")
        print(f"     Documents: {stats.get('count', 0)}")
        
        return {'status': 'OK', **stats}
        
    except Exception as e:
        print(f"  ❌ Database error: {e}")
        return {'status': 'ERROR', 'error': str(e)}


def check_embeddings():
    """Check embedding model."""
    print("\n🧠 Checking Embedding Model...")
    
    try:
        from src.embeddings.embed import EmbeddingGenerator
        
        start = time.time()
        generator = EmbeddingGenerator()
        load_time = time.time() - start
        
        print(f"  ✅ Model loaded in {load_time:.2f}s")
        print(f"     Model: {generator.model_name}")
        print(f"     Device: {generator.device}")
        print(f"     Dimensions: {generator.dimension}")
        
        # Test embedding
        start = time.time()
        test_text = "This is a test sentence for embedding."
        embedding = generator.generate_embedding(test_text)
        embed_time = time.time() - start
        
        print(f"  ✅ Test embedding generated in {embed_time:.4f}s")
        
        return {
            'status': 'OK',
            'model': generator.model_name,
            'device': generator.device,
            'dimension': generator.dimension,
            'load_time': load_time,
            'embed_time': embed_time
        }
        
    except Exception as e:
        print(f"  ❌ Embedding error: {e}")
        return {'status': 'ERROR', 'error': str(e)}


def check_llm():
    """Check LLM connection."""
    print("\n🤖 Checking LLM (Ollama)...")
    
    try:
        import requests
        from src.utils.config import load_config
        
        config = load_config()
        llm_config = config.get('llm', {})
        base_url = llm_config.get('base_url', 'http://localhost:11434')
        model = llm_config.get('model', 'phi3:mini')
        
        # Check Ollama is running
        try:
            response = requests.get(f"{base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [m.get('name', '') for m in models]
                print(f"  ✅ Ollama running at {base_url}")
                print(f"     Available models: {len(models)}")
                
                # Check target model
                if any(model in name for name in model_names):
                    print(f"  ✅ Target model '{model}' available")
                    model_status = 'OK'
                else:
                    print(f"  ⚠️ Target model '{model}' not found")
                    print(f"     Pull it with: ollama pull {model}")
                    model_status = 'MISSING_MODEL'
                
                return {
                    'status': model_status,
                    'base_url': base_url,
                    'target_model': model,
                    'available_models': model_names
                }
            else:
                print(f"  ⚠️ Ollama returned status {response.status_code}")
                return {'status': 'ERROR', 'error': f'Status {response.status_code}'}
                
        except requests.exceptions.ConnectionError:
            print(f"  ❌ Cannot connect to Ollama at {base_url}")
            print(f"     Start Ollama with: ollama serve")
            return {'status': 'OFFLINE', 'base_url': base_url}
            
    except Exception as e:
        print(f"  ❌ LLM check error: {e}")
        return {'status': 'ERROR', 'error': str(e)}


def check_nltk_data():
    """Check NLTK data availability."""
    print("\n📖 Checking NLTK Data...")
    
    try:
        import nltk
        from nltk.data import find
        
        required = ['punkt', 'averaged_perceptron_tagger', 'stopwords']
        missing = []
        
        for resource in required:
            try:
                # Different lookup methods for different types
                if resource == 'punkt':
                    find('tokenizers/punkt')
                elif resource == 'stopwords':
                    find('corpora/stopwords')
                else:
                    find(f'taggers/{resource}')
                print(f"  ✅ {resource}")
            except LookupError:
                missing.append(resource)
                print(f"  ❌ {resource} (MISSING)")
        
        if missing:
            print(f"\n  To install: python -c \"import nltk; nltk.download({missing})\"")
            return {'status': 'INCOMPLETE', 'missing': missing}
        
        return {'status': 'OK'}
        
    except Exception as e:
        print(f"  ❌ NLTK check error: {e}")
        return {'status': 'ERROR', 'error': str(e)}


def test_query(query: str):
    """Run a test query through the pipeline."""
    print(f"\n🔍 Testing Query: '{query}'")
    print("-" * 60)
    
    try:
        from src.pipeline.rag_pipeline import create_pipeline
        
        # Try with mock first
        print("  Creating pipeline (mock mode)...")
        pipeline = create_pipeline(use_mock_llm=True)
        
        print("  Processing query...")
        start = time.time()
        response = pipeline.process_query(query)
        elapsed = time.time() - start
        
        print(f"\n  ✅ Query processed in {elapsed:.2f}s")
        print(f"     Intent: {response.intent}")
        print(f"     Sources: {len(response.sources)}")
        print(f"     Refused: {response.refused}")
        print(f"     Confidence: {response.confidence:.1%}")
        
        if response.answer:
            print(f"     Answer preview: {response.answer[:100]}...")
        
        return {
            'status': 'OK',
            'processing_time': elapsed,
            'intent': response.intent,
            'source_count': len(response.sources),
            'refused': response.refused,
            'confidence': response.confidence
        }
        
    except Exception as e:
        print(f"  ❌ Query test failed: {e}")
        import traceback
        traceback.print_exc()
        return {'status': 'ERROR', 'error': str(e)}


def run_full_diagnostic():
    """Run all diagnostic checks."""
    print("\n" + "="*60)
    print("🔧 TUNISIAN HERITAGE RAG SYSTEM - DIAGNOSTICS")
    print("="*60)
    print(f"Time: {datetime.now().isoformat()}")
    print(f"Python: {sys.version}")
    
    results = {
        'timestamp': datetime.now().isoformat(),
        'python_version': sys.version,
        'checks': {}
    }
    
    # Run all checks
    results['checks']['dependencies'] = check_dependencies()
    results['checks']['config'] = check_config()
    results['checks']['data_directory'] = check_data_directory()
    results['checks']['nltk'] = check_nltk_data()
    results['checks']['embeddings'] = check_embeddings()
    results['checks']['vectordb'] = check_vectordb()
    results['checks']['llm'] = check_llm()
    
    # Summary
    print("\n" + "="*60)
    print("📊 SUMMARY")
    print("="*60)
    
    all_ok = True
    for check, result in results['checks'].items():
        status = result.get('status', 'UNKNOWN')
        icon = '✅' if status == 'OK' else '⚠️' if status in ['INCOMPLETE', 'MISSING_MODEL'] else '❌'
        print(f"  {icon} {check}: {status}")
        if status not in ['OK']:
            all_ok = False
    
    if all_ok:
        print("\n✅ All systems operational!")
    else:
        print("\n⚠️ Some issues detected. Check details above.")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Diagnostics for the Tunisian Heritage RAG system"
    )
    parser.add_argument(
        '--component',
        type=str,
        choices=['dependencies', 'config', 'data', 'vectordb', 'embeddings', 'llm', 'nltk'],
        help='Check specific component only'
    )
    parser.add_argument(
        '--test-query',
        type=str,
        default=None,
        help='Run a test query through the pipeline'
    )
    parser.add_argument(
        '--export',
        type=str,
        default=None,
        help='Export diagnostics to JSON file'
    )
    
    args = parser.parse_args()
    
    # Run specific check or full diagnostic
    if args.component:
        component_checks = {
            'dependencies': check_dependencies,
            'config': check_config,
            'data': check_data_directory,
            'vectordb': check_vectordb,
            'embeddings': check_embeddings,
            'llm': check_llm,
            'nltk': check_nltk_data
        }
        results = component_checks[args.component]()
    elif args.test_query:
        results = test_query(args.test_query)
    else:
        results = run_full_diagnostic()
    
    # Export if requested
    if args.export:
        with open(args.export, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n📄 Diagnostics exported to: {args.export}")


if __name__ == "__main__":
    main()
