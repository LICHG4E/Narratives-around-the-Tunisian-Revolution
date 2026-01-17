#!/usr/bin/env python
"""
Query interface for the RAG system.

Usage:
    python query.py                  # Interactive mode
    python query.py "Your question"  # Single query
    python query.py --mock "Test"    # Use mock LLM (no Ollama needed)
"""

import os
import sys
import argparse
import json
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.config import load_config, get_default_config
from src.utils.logger import setup_logging
from src.pipeline.rag_pipeline import RAGPipeline, create_pipeline


def print_header():
    """Print welcome header."""
    print("\n" + "="*60)
    print("🇹🇳 TUNISIAN HERITAGE RAG SYSTEM")
    print("   Question Answering on the Tunisian Revolution")
    print("="*60)
    print("\nCommands:")
    print("  /quit or /exit  - Exit the program")
    print("  /status         - Show system status")
    print("  /help           - Show this help")
    print("  /sources        - Toggle source display")
    print("  /json           - Toggle JSON output")
    print()


def interactive_mode(pipeline: RAGPipeline):
    """Run interactive query mode."""
    print_header()
    
    show_sources = True
    json_output = False
    
    while True:
        try:
            # Get user input
            query = input("\n📝 Your question: ").strip()
            
            if not query:
                continue
            
            # Handle commands
            if query.lower() in ['/quit', '/exit', '/q']:
                print("\n👋 Goodbye!")
                break
                
            elif query.lower() == '/status':
                status = pipeline.get_system_status()
                print("\n📊 System Status:")
                print(json.dumps(status, indent=2, default=str))
                continue
                
            elif query.lower() == '/help':
                print_header()
                continue
                
            elif query.lower() == '/sources':
                show_sources = not show_sources
                print(f"📚 Source display: {'ON' if show_sources else 'OFF'}")
                continue
                
            elif query.lower() == '/json':
                json_output = not json_output
                print(f"📄 JSON output: {'ON' if json_output else 'OFF'}")
                continue
            
            # Process query
            print("\n🔍 Processing...", end='', flush=True)
            response = pipeline.process_query(query)
            print("\r" + " "*20 + "\r", end='')  # Clear processing message
            
            # Display response
            if json_output:
                print(json.dumps(response.to_dict(), indent=2, ensure_ascii=False))
            else:
                print("\n" + "-"*60)
                
                if response.refused:
                    print(f"⚠️ {response.refusal_reason}")
                else:
                    print(f"💬 Answer:\n{response.answer}")
                    
                    if show_sources and response.sources:
                        print(f"\n📚 Sources ({len(response.sources)}):")
                        for i, src in enumerate(response.sources, 1):
                            title = src.get('title', src.get('chunk_id', 'Unknown'))
                            sim = src.get('similarity', 0)
                            lang = src.get('language', '?')
                            print(f"  [{i}] {title} ({lang}) - {sim:.1%}")
                    
                    print(f"\n🎯 Confidence: {response.confidence:.1%}")
                
                print(f"⏱️ Time: {response.processing_time:.2f}s")
                print("-"*60)
            
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")


def single_query_mode(pipeline: RAGPipeline, query: str, json_output: bool = False):
    """Process a single query and exit."""
    response = pipeline.process_query(query)
    
    if json_output:
        print(json.dumps(response.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(response.format_for_display())


def batch_mode(pipeline: RAGPipeline, queries_file: str, output_file: str = None):
    """Process queries from a file."""
    # Read queries
    with open(queries_file, 'r', encoding='utf-8') as f:
        queries = [line.strip() for line in f if line.strip() and not line.startswith('#')]
    
    print(f"Processing {len(queries)} queries...")
    
    results = []
    for i, query in enumerate(queries, 1):
        print(f"[{i}/{len(queries)}] {query[:50]}...")
        response = pipeline.process_query(query)
        results.append(response.to_dict())
    
    # Output results
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to: {output_file}")
    else:
        print(json.dumps(results, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(
        description="Query the Tunisian Heritage RAG system"
    )
    parser.add_argument(
        'query',
        nargs='?',
        default=None,
        help='Question to ask (omit for interactive mode)'
    )
    parser.add_argument(
        '--batch',
        type=str,
        default=None,
        help='File containing queries (one per line)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output file for batch results'
    )
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to configuration file'
    )
    parser.add_argument(
        '--json',
        action='store_true',
        help='Output in JSON format'
    )
    parser.add_argument(
        '--mock',
        action='store_true',
        help='Use mock LLM (for testing without Ollama)'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    try:
        if args.config:
            config = load_config(args.config)
        else:
            config = load_config()
    except FileNotFoundError:
        config = get_default_config()
    
    # Setup logging (minimal for query interface)
    config['logging'] = config.get('logging', {})
    config['logging']['level'] = 'WARNING'
    
    # Initialize pipeline
    print("🔄 Initializing RAG system...")
    try:
        pipeline = create_pipeline(use_mock_llm=args.mock)
        print("✅ System ready!")
    except Exception as e:
        print(f"❌ Failed to initialize: {e}")
        sys.exit(1)
    
    # Route to appropriate mode
    if args.batch:
        batch_mode(pipeline, args.batch, args.output)
    elif args.query:
        single_query_mode(pipeline, args.query, args.json)
    else:
        interactive_mode(pipeline)


if __name__ == "__main__":
    main()
