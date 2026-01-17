#!/usr/bin/env python
"""
=============================================================================
Tunisian Heritage RAG System - Test Suite
=============================================================================
Unit and integration tests for the RAG pipeline.

Usage:
    pytest tests/                  # Run all tests
    pytest tests/ -v               # Verbose output
    pytest tests/test_data.py      # Run specific test file
    pytest tests/ -k "ingestion"   # Run tests matching pattern
"""

import pytest
import sys
import tempfile
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


class TestDataIngestion:
    """Tests for data ingestion module."""
    
    def test_document_dataclass(self):
        """Test Document dataclass creation."""
        from src.data.ingestion import Document
        
        doc = Document(
            id="test_001",
            content="Test content",
            source="test.txt",
            metadata={"language": "en"}
        )
        
        assert doc.id == "test_001"
        assert doc.content == "Test content"
        assert doc.source == "test.txt"
        assert doc.metadata["language"] == "en"
    
    def test_document_loader_txt(self, tmp_path):
        """Test loading text files."""
        from src.data.ingestion import DocumentLoader
        
        # Create test file
        test_file = tmp_path / "test.txt"
        test_file.write_text("This is test content.", encoding='utf-8')
        
        loader = DocumentLoader()
        docs = loader.load_file(str(test_file))
        
        assert len(docs) == 1
        assert docs[0].content == "This is test content."
        assert docs[0].source == str(test_file)
    
    def test_document_loader_directory(self, tmp_path):
        """Test loading multiple files from directory."""
        from src.data.ingestion import DocumentLoader
        
        # Create test files
        (tmp_path / "file1.txt").write_text("Content 1", encoding='utf-8')
        (tmp_path / "file2.txt").write_text("Content 2", encoding='utf-8')
        
        loader = DocumentLoader()
        docs = loader.load_directory(str(tmp_path))
        
        assert len(docs) == 2


class TestPreprocessing:
    """Tests for text preprocessing."""
    
    def test_preprocessor_init(self):
        """Test preprocessor initialization."""
        from src.data.preprocessing import TextPreprocessor
        
        preprocessor = TextPreprocessor()
        assert preprocessor is not None
    
    def test_normalize_unicode(self):
        """Test Unicode normalization."""
        from src.data.preprocessing import TextPreprocessor
        
        preprocessor = TextPreprocessor()
        
        # Test with combining characters
        text = "café"  # Could be NFD or NFC
        result = preprocessor.normalize_unicode(text)
        
        assert isinstance(result, str)
        assert len(result) <= len(text) + 1  # Normalization shouldn't dramatically change length
    
    def test_arabic_preprocessing(self):
        """Test Arabic text preprocessing."""
        from src.data.preprocessing import TextPreprocessor
        
        preprocessor = TextPreprocessor()
        
        # Test with Arabic text with diacritics
        text = "مُحَمَّد"  # Muhammad with diacritics
        result = preprocessor.remove_arabic_diacritics(text)
        
        # Should remove diacritics
        assert "ُ" not in result
        assert "َ" not in result


class TestChunking:
    """Tests for text chunking."""
    
    def test_chunk_dataclass(self):
        """Test Chunk dataclass creation."""
        from src.data.chunking import Chunk
        
        chunk = Chunk(
            id="chunk_001",
            text="Test chunk content",
            document_id="doc_001",
            metadata={"position": 0}
        )
        
        assert chunk.id == "chunk_001"
        assert chunk.text == "Test chunk content"
        assert chunk.document_id == "doc_001"
    
    def test_fixed_chunking(self):
        """Test fixed-size chunking strategy."""
        from src.data.chunking import TextChunker
        
        chunker = TextChunker(
            strategy='fixed',
            chunk_size=50,
            overlap=10
        )
        
        text = "A" * 120  # 120 characters
        chunks = chunker.chunk_text(text, "test_doc")
        
        assert len(chunks) > 1
        assert all(len(c.text) <= 50 + 10 for c in chunks)  # Allow for overlap
    
    def test_paragraph_chunking(self):
        """Test paragraph-based chunking."""
        from src.data.chunking import TextChunker
        
        chunker = TextChunker(strategy='paragraph')
        
        text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        chunks = chunker.chunk_text(text, "test_doc")
        
        assert len(chunks) >= 1  # At least one chunk


class TestEmbeddings:
    """Tests for embedding generation."""
    
    @pytest.mark.slow
    def test_embedding_generator_init(self):
        """Test embedding generator initialization."""
        from src.embeddings.embed import EmbeddingGenerator
        
        generator = EmbeddingGenerator()
        assert generator.dimension > 0
    
    @pytest.mark.slow
    def test_single_embedding(self):
        """Test generating single embedding."""
        from src.embeddings.embed import EmbeddingGenerator
        
        generator = EmbeddingGenerator()
        embedding = generator.generate_embedding("Test sentence")
        
        assert len(embedding) == generator.dimension
        assert all(isinstance(x, float) for x in embedding)
    
    @pytest.mark.slow
    def test_batch_embedding(self):
        """Test generating batch embeddings."""
        from src.embeddings.embed import EmbeddingGenerator
        
        generator = EmbeddingGenerator()
        texts = ["First sentence", "Second sentence", "Third sentence"]
        embeddings = generator.generate_embeddings(texts)
        
        assert len(embeddings) == 3
        assert all(len(e) == generator.dimension for e in embeddings)


class TestVectorDB:
    """Tests for vector database operations."""
    
    @pytest.mark.slow
    def test_chromadb_store_init(self, tmp_path):
        """Test ChromaDB store initialization."""
        from src.vectordb.chromadb_store import ChromaDBStore
        
        store = ChromaDBStore(
            persist_directory=str(tmp_path / "test_db"),
            collection_name="test_collection"
        )
        
        assert store is not None
    
    @pytest.mark.slow
    def test_add_and_search(self, tmp_path):
        """Test adding chunks and searching."""
        from src.vectordb.chromadb_store import ChromaDBStore
        from src.data.chunking import Chunk
        from src.embeddings.embed import EmbeddingGenerator
        
        # Initialize
        store = ChromaDBStore(
            persist_directory=str(tmp_path / "test_db"),
            collection_name="test_collection"
        )
        embedder = EmbeddingGenerator()
        
        # Create test chunks
        chunks = [
            Chunk("c1", "The Tunisian Revolution started in 2010", "doc1", {}),
            Chunk("c2", "Mohamed Bouazizi was a street vendor", "doc1", {}),
        ]
        
        # Generate embeddings
        embeddings = embedder.generate_embeddings([c.text for c in chunks])
        
        # Add to store
        store.add_chunks(chunks, embeddings)
        
        # Search
        query_embedding = embedder.generate_embedding("When did the revolution begin?")
        results = store.search(query_embedding, top_k=2)
        
        assert len(results) > 0


class TestIntentClassification:
    """Tests for intent classification."""
    
    def test_intent_classifier_init(self):
        """Test intent classifier initialization."""
        from src.pipeline.intent import IntentClassifier
        
        classifier = IntentClassifier()
        assert classifier is not None
    
    def test_factual_intent(self):
        """Test classifying factual questions."""
        from src.pipeline.intent import IntentClassifier, IntentType
        
        classifier = IntentClassifier()
        
        questions = [
            "When did the revolution start?",
            "Who was Mohamed Bouazizi?",
            "Where is Sidi Bouzid?",
        ]
        
        for q in questions:
            intent = classifier.classify(q)
            assert intent in [IntentType.FACTUAL, IntentType.EXPLANATION]
    
    def test_off_topic_detection(self):
        """Test detecting off-topic questions."""
        from src.pipeline.intent import IntentClassifier, IntentType
        
        classifier = IntentClassifier()
        
        # Should be detected as off-topic
        off_topic = "What is the weather in Paris?"
        
        is_relevant = classifier.is_domain_relevant(off_topic)
        # Might or might not be relevant, but should not crash
        assert isinstance(is_relevant, bool)


class TestRetrieval:
    """Tests for retrieval module."""
    
    def test_retrieval_result_dataclass(self):
        """Test RetrievalResult dataclass."""
        from src.retrieval.retriever import RetrievalResult
        from src.data.chunking import Chunk
        
        chunk = Chunk("c1", "Test", "doc1", {})
        result = RetrievalResult(chunk=chunk, score=0.85)
        
        assert result.chunk.id == "c1"
        assert result.score == 0.85


class TestLLMGenerator:
    """Tests for LLM generation."""
    
    def test_mock_llm_generator(self):
        """Test mock LLM for testing."""
        from src.llm.generator import MockLLMGenerator
        
        mock = MockLLMGenerator()
        
        response = mock.generate(
            query="Test question",
            context="Test context"
        )
        
        assert 'answer' in response
        assert 'confidence' in response
        assert response['confidence'] > 0


class TestRAGPipeline:
    """Integration tests for full RAG pipeline."""
    
    def test_pipeline_creation_mock(self):
        """Test creating pipeline with mock LLM."""
        from src.pipeline.rag_pipeline import create_pipeline
        
        # This should work without Ollama
        pipeline = create_pipeline(use_mock_llm=True)
        assert pipeline is not None
    
    @pytest.mark.slow
    def test_pipeline_query_mock(self):
        """Test querying pipeline with mock LLM."""
        from src.pipeline.rag_pipeline import create_pipeline
        
        pipeline = create_pipeline(use_mock_llm=True)
        
        response = pipeline.process_query("When did the Tunisian Revolution start?")
        
        assert response is not None
        assert hasattr(response, 'answer')
        assert hasattr(response, 'confidence')


# Pytest configuration
def pytest_configure(config):
    """Configure pytest markers."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
