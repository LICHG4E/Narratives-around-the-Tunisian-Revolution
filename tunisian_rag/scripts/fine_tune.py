#!/usr/bin/env python
"""
=============================================================================
Tunisian Heritage RAG System - Fine-Tuning Utilities
=============================================================================
Tools for prompt tuning, evaluation, and system optimization.

This module provides utilities for:
- Generating training data from existing Q&A pairs
- Evaluating retrieval quality
- Prompt template experimentation
- System performance benchmarking

Usage:
    python fine_tune.py --eval evaluation_set.json   # Evaluate retrieval
    python fine_tune.py --generate-prompts           # Generate prompt variants
    python fine_tune.py --benchmark                  # Performance benchmark
    python fine_tune.py --create-eval-set 20         # Create evaluation dataset
"""

import os
import sys
import argparse
import json
import time
import random
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


@dataclass
class EvaluationSample:
    """Single evaluation sample."""
    question: str
    expected_sources: List[str]  # Document IDs or keywords
    language: str
    intent_type: str
    difficulty: str  # easy, medium, hard


@dataclass
class EvaluationResult:
    """Result of evaluating a single sample."""
    question: str
    retrieved_sources: List[str]
    expected_sources: List[str]
    precision: float
    recall: float
    f1_score: float
    retrieval_time: float
    correct_intent: bool


def create_evaluation_set(num_samples: int = 20) -> List[Dict]:
    """
    Create a sample evaluation dataset for the Tunisian Revolution domain.
    In production, this would be manually curated with verified answers.
    """
    print(f"📝 Creating evaluation set with {num_samples} samples...")
    
    # Sample questions covering different intents and languages
    evaluation_samples = [
        # English - Factual
        {
            "question": "When did the Tunisian Revolution start?",
            "expected_keywords": ["december 2010", "17 december", "bouazizi"],
            "language": "en",
            "intent_type": "FACTUAL",
            "difficulty": "easy"
        },
        {
            "question": "Who was Mohamed Bouazizi?",
            "expected_keywords": ["street vendor", "self-immolation", "sidi bouzid"],
            "language": "en",
            "intent_type": "FACTUAL",
            "difficulty": "easy"
        },
        {
            "question": "What caused the Tunisian Revolution?",
            "expected_keywords": ["unemployment", "corruption", "bouazizi", "poverty"],
            "language": "en",
            "intent_type": "EXPLANATION",
            "difficulty": "medium"
        },
        {
            "question": "How did the Tunisian Revolution end?",
            "expected_keywords": ["ben ali", "fled", "january 2011", "saudi arabia"],
            "language": "en",
            "intent_type": "FACTUAL",
            "difficulty": "medium"
        },
        {
            "question": "What was the role of social media in the Tunisian Revolution?",
            "expected_keywords": ["facebook", "twitter", "internet", "protests"],
            "language": "en",
            "intent_type": "EXPLANATION",
            "difficulty": "hard"
        },
        # French - Factual
        {
            "question": "Quand a commencé la révolution tunisienne?",
            "expected_keywords": ["décembre 2010", "17 décembre", "bouazizi"],
            "language": "fr",
            "intent_type": "FACTUAL",
            "difficulty": "easy"
        },
        {
            "question": "Qui était Ben Ali?",
            "expected_keywords": ["président", "tunisie", "dictateur", "1987"],
            "language": "fr",
            "intent_type": "FACTUAL",
            "difficulty": "easy"
        },
        {
            "question": "Quelles étaient les causes de la révolution?",
            "expected_keywords": ["chômage", "corruption", "pauvreté", "bouazizi"],
            "language": "fr",
            "intent_type": "EXPLANATION",
            "difficulty": "medium"
        },
        # Arabic - Factual
        {
            "question": "من هو محمد البوعزيزي؟",
            "expected_keywords": ["بائع", "سيدي بوزيد", "حرق", "ثورة"],
            "language": "ar",
            "intent_type": "FACTUAL",
            "difficulty": "easy"
        },
        {
            "question": "متى بدأت الثورة التونسية؟",
            "expected_keywords": ["ديسمبر", "2010", "17", "البوعزيزي"],
            "language": "ar",
            "intent_type": "FACTUAL",
            "difficulty": "easy"
        },
        # Timeline
        {
            "question": "What were the main events of the Tunisian Revolution?",
            "expected_keywords": ["bouazizi", "protests", "ben ali", "january"],
            "language": "en",
            "intent_type": "TIMELINE",
            "difficulty": "medium"
        },
        # Comparison
        {
            "question": "How did the Tunisian Revolution compare to the Egyptian Revolution?",
            "expected_keywords": ["arab spring", "egypt", "mubarak", "tunisia"],
            "language": "en",
            "intent_type": "COMPARISON",
            "difficulty": "hard"
        },
    ]
    
    # Select samples up to requested number
    selected = evaluation_samples[:num_samples] if num_samples <= len(evaluation_samples) else evaluation_samples
    
    print(f"  ✅ Created {len(selected)} evaluation samples")
    
    return selected


def evaluate_retrieval(eval_file: str) -> Dict:
    """
    Evaluate retrieval quality against an evaluation set.
    """
    print(f"\n📊 Evaluating retrieval quality...")
    print(f"   Evaluation file: {eval_file}")
    
    # Load evaluation set
    with open(eval_file, 'r', encoding='utf-8') as f:
        eval_set = json.load(f)
    
    print(f"   Samples: {len(eval_set)}")
    
    # Initialize retriever
    from src.retrieval.retriever import Retriever
    from src.vectordb.chromadb_store import ChromaDBStore
    from src.embeddings.embed import EmbeddingGenerator
    
    embedder = EmbeddingGenerator()
    store = ChromaDBStore()
    retriever = Retriever(store, embedder)
    
    results = []
    total_precision = 0
    total_recall = 0
    total_time = 0
    intent_correct = 0
    
    for i, sample in enumerate(eval_set, 1):
        question = sample['question']
        expected_keywords = sample.get('expected_keywords', [])
        
        print(f"\n[{i}/{len(eval_set)}] {question[:50]}...")
        
        # Time retrieval
        start = time.time()
        response = retriever.retrieve(question, top_k=5)
        retrieval_time = time.time() - start
        
        # Check if expected keywords appear in retrieved content
        retrieved_texts = [r.chunk.text.lower() for r in response.results]
        combined_text = ' '.join(retrieved_texts)
        
        found_keywords = [kw for kw in expected_keywords if kw.lower() in combined_text]
        
        # Calculate metrics
        if expected_keywords:
            recall = len(found_keywords) / len(expected_keywords)
            precision = len(found_keywords) / max(1, len(response.results))
        else:
            recall = 1.0
            precision = 1.0
        
        f1 = 2 * (precision * recall) / max(0.001, precision + recall)
        
        result = {
            'question': question,
            'retrieved_count': len(response.results),
            'found_keywords': found_keywords,
            'total_keywords': len(expected_keywords),
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'retrieval_time': retrieval_time
        }
        results.append(result)
        
        total_precision += precision
        total_recall += recall
        total_time += retrieval_time
        
        print(f"   Recall: {recall:.1%} ({len(found_keywords)}/{len(expected_keywords)} keywords)")
        print(f"   Time: {retrieval_time:.3f}s")
    
    # Summary
    avg_precision = total_precision / len(eval_set)
    avg_recall = total_recall / len(eval_set)
    avg_f1 = 2 * (avg_precision * avg_recall) / max(0.001, avg_precision + avg_recall)
    avg_time = total_time / len(eval_set)
    
    summary = {
        'total_samples': len(eval_set),
        'avg_precision': avg_precision,
        'avg_recall': avg_recall,
        'avg_f1': avg_f1,
        'avg_retrieval_time': avg_time,
        'total_time': total_time,
        'results': results
    }
    
    print("\n" + "="*60)
    print("📊 RETRIEVAL EVALUATION SUMMARY")
    print("="*60)
    print(f"  Samples:     {len(eval_set)}")
    print(f"  Avg Recall:  {avg_recall:.1%}")
    print(f"  Avg F1:      {avg_f1:.1%}")
    print(f"  Avg Time:    {avg_time:.3f}s")
    
    return summary


def generate_prompt_variants() -> Dict:
    """
    Generate and test different prompt templates for RAG.
    """
    print("\n📝 Generating prompt variants...")
    
    # Different prompt templates to experiment with
    prompt_templates = {
        'concise': {
            'system': """You are an expert on Tunisian history. Answer concisely using only the provided context.""",
            'user': """Context:
{context}

Question: {question}
Answer in 2-3 sentences:"""
        },
        'detailed': {
            'system': """You are a knowledgeable historian specializing in Tunisian history and the 2010-2011 Revolution. 
Provide detailed, well-structured answers based on the given context. Cite sources when possible.""",
            'user': """Based on the following historical documents:

{context}

Question: {question}

Provide a comprehensive answer:"""
        },
        'multilingual': {
            'system': """أنت مؤرخ خبير بالتاريخ التونسي. You are an expert on Tunisian history. Vous êtes un expert de l'histoire tunisienne.
Answer in the same language as the question.""",
            'user': """المصادر / Sources / Sources:
{context}

Question: {question}
Answer:"""
        },
        'academic': {
            'system': """You are an academic researcher writing about the Tunisian Revolution.
Provide evidence-based answers with proper attribution. Acknowledge uncertainty when information is incomplete.""",
            'user': """Historical Context:
{context}

Research Question: {question}

Analysis (cite specific passages where applicable):"""
        }
    }
    
    print(f"  Generated {len(prompt_templates)} prompt variants:")
    for name in prompt_templates:
        print(f"    - {name}")
    
    return prompt_templates


def benchmark_system() -> Dict:
    """
    Run performance benchmarks on the RAG system.
    """
    print("\n⚡ Running performance benchmarks...")
    
    benchmarks = {
        'embedding_speed': {},
        'retrieval_speed': {},
        'pipeline_speed': {},
        'memory_usage': {}
    }
    
    # Test queries of varying length
    test_queries = [
        "Who was Bouazizi?",  # Short
        "What caused the Tunisian Revolution and how did it start?",  # Medium
        "Explain the timeline of events from December 2010 to January 2011 during the Tunisian Revolution, including the role of social media and international response.",  # Long
    ]
    
    # Embedding benchmark
    print("\n  📊 Embedding Benchmark:")
    try:
        from src.embeddings.embed import EmbeddingGenerator
        embedder = EmbeddingGenerator()
        
        for i, query in enumerate(test_queries):
            times = []
            for _ in range(5):
                start = time.time()
                embedder.generate_embedding(query)
                times.append(time.time() - start)
            
            avg_time = sum(times) / len(times)
            benchmarks['embedding_speed'][f'query_{i}_len_{len(query)}'] = {
                'avg_time': avg_time,
                'query_length': len(query)
            }
            print(f"     Query {i+1} ({len(query)} chars): {avg_time*1000:.2f}ms avg")
    except Exception as e:
        print(f"     ❌ Embedding benchmark failed: {e}")
    
    # Retrieval benchmark
    print("\n  📊 Retrieval Benchmark:")
    try:
        from src.retrieval.retriever import Retriever
        from src.vectordb.chromadb_store import ChromaDBStore
        
        store = ChromaDBStore()
        retriever = Retriever(store, embedder)
        
        for i, query in enumerate(test_queries):
            times = []
            for _ in range(3):
                start = time.time()
                retriever.retrieve(query, top_k=5)
                times.append(time.time() - start)
            
            avg_time = sum(times) / len(times)
            benchmarks['retrieval_speed'][f'query_{i}'] = {
                'avg_time': avg_time,
                'query_length': len(query)
            }
            print(f"     Query {i+1}: {avg_time*1000:.2f}ms avg")
    except Exception as e:
        print(f"     ❌ Retrieval benchmark failed: {e}")
    
    # Full pipeline benchmark (mock LLM)
    print("\n  📊 Pipeline Benchmark (Mock LLM):")
    try:
        from src.pipeline.rag_pipeline import create_pipeline
        
        pipeline = create_pipeline(use_mock_llm=True)
        
        for i, query in enumerate(test_queries):
            start = time.time()
            pipeline.process_query(query)
            elapsed = time.time() - start
            
            benchmarks['pipeline_speed'][f'query_{i}'] = {
                'time': elapsed,
                'query_length': len(query)
            }
            print(f"     Query {i+1}: {elapsed*1000:.2f}ms")
    except Exception as e:
        print(f"     ❌ Pipeline benchmark failed: {e}")
    
    # Summary
    print("\n" + "="*60)
    print("⚡ BENCHMARK SUMMARY")
    print("="*60)
    
    if benchmarks['embedding_speed']:
        avg_embed = sum(b['avg_time'] for b in benchmarks['embedding_speed'].values()) / len(benchmarks['embedding_speed'])
        print(f"  Avg Embedding Time: {avg_embed*1000:.2f}ms")
    
    if benchmarks['retrieval_speed']:
        avg_retrieval = sum(b['avg_time'] for b in benchmarks['retrieval_speed'].values()) / len(benchmarks['retrieval_speed'])
        print(f"  Avg Retrieval Time: {avg_retrieval*1000:.2f}ms")
    
    if benchmarks['pipeline_speed']:
        avg_pipeline = sum(b['time'] for b in benchmarks['pipeline_speed'].values()) / len(benchmarks['pipeline_speed'])
        print(f"  Avg Pipeline Time:  {avg_pipeline*1000:.2f}ms")
    
    return benchmarks


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tuning and evaluation utilities"
    )
    parser.add_argument(
        '--eval',
        type=str,
        help='Evaluate retrieval using JSON evaluation set'
    )
    parser.add_argument(
        '--create-eval-set',
        type=int,
        metavar='N',
        help='Create evaluation set with N samples'
    )
    parser.add_argument(
        '--generate-prompts',
        action='store_true',
        help='Generate prompt template variants'
    )
    parser.add_argument(
        '--benchmark',
        action='store_true',
        help='Run performance benchmarks'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output file for results'
    )
    
    args = parser.parse_args()
    
    results = None
    
    if args.create_eval_set:
        results = create_evaluation_set(args.create_eval_set)
        # Default output
        if not args.output:
            args.output = str(project_root / 'evaluation_set.json')
    
    elif args.eval:
        results = evaluate_retrieval(args.eval)
    
    elif args.generate_prompts:
        results = generate_prompt_variants()
    
    elif args.benchmark:
        results = benchmark_system()
    
    else:
        # Default: run benchmark
        results = benchmark_system()
    
    # Save results if output specified
    if args.output and results:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n📄 Results saved to: {args.output}")


if __name__ == "__main__":
    main()
