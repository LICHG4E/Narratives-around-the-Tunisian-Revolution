# Tunisian Heritage RAG System - Tests

This directory contains the test suite for the RAG pipeline.

## Running Tests

```bash
# Run all tests
pytest tests/

# Run with verbose output
pytest tests/ -v

# Run specific test file
pytest tests/test_pipeline.py

# Run tests matching pattern
pytest tests/ -k "ingestion"

# Skip slow tests (embedding/retrieval)
pytest tests/ -m "not slow"

# Run with coverage report
pytest tests/ --cov=src --cov-report=html
```

## Test Categories

- **TestDataIngestion**: Document loading and parsing
- **TestPreprocessing**: Text normalization and cleaning
- **TestChunking**: Text segmentation strategies
- **TestEmbeddings**: Embedding generation (marked as slow)
- **TestVectorDB**: ChromaDB operations (marked as slow)
- **TestIntentClassification**: Query intent detection
- **TestRetrieval**: Search and ranking
- **TestLLMGenerator**: LLM response generation
- **TestRAGPipeline**: End-to-end integration tests
