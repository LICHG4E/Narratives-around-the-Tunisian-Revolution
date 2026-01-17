"""
Text chunking module - splits documents into smaller pieces for embedding.
Supports fixed-size, paragraph, and semantic chunking strategies.
"""

import re
from typing import Dict, List, Optional, Any, Iterator
from dataclasses import dataclass, field
from pathlib import Path

# Tokenization
try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False

# NLTK for sentence splitting
try:
    import nltk
    from nltk.tokenize import sent_tokenize
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.utils.logger import get_logger

logger = get_logger("chunking")


@dataclass
class Chunk:
    """
    Represents a text chunk with metadata.
    """
    chunk_id: str                         # Unique chunk identifier
    content: str                          # Chunk text content
    doc_id: str                           # Parent document ID
    chunk_index: int                      # Position in document
    start_char: int                       # Start character position
    end_char: int                         # End character position
    token_count: int                      # Approximate token count
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert chunk to dictionary."""
        return {
            'chunk_id': self.chunk_id,
            'content': self.content,
            'doc_id': self.doc_id,
            'chunk_index': self.chunk_index,
            'start_char': self.start_char,
            'end_char': self.end_char,
            'token_count': self.token_count,
            'metadata': self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Chunk':
        """Create chunk from dictionary."""
        return cls(**data)


class TextChunker:
    """
    Chunks text using various strategies optimized for RAG retrieval.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        
        # Chunking parameters
        chunk_config = self.config.get('chunking', {})
        self.strategy = chunk_config.get('strategy', 'semantic')
        self.chunk_size = chunk_config.get('chunk_size', 512)
        self.chunk_overlap = chunk_config.get('chunk_overlap', 50)
        self.min_chunk_size = chunk_config.get('min_chunk_size', 100)
        self.max_chunk_size = chunk_config.get('max_chunk_size', 1000)
        
        # Initialize tokenizer for accurate token counting
        self._init_tokenizer()
        
        # Download NLTK data if needed
        if NLTK_AVAILABLE:
            try:
                nltk.data.find('tokenizers/punkt')
            except LookupError:
                logger.info("Downloading NLTK punkt tokenizer...")
                nltk.download('punkt', quiet=True)
                nltk.download('punkt_tab', quiet=True)
    
    def _init_tokenizer(self):
        """Initialize tokenizer for token counting."""
        if TIKTOKEN_AVAILABLE:
            try:
                self.tokenizer = tiktoken.get_encoding("cl100k_base")
                self.use_tiktoken = True
            except:
                self.tokenizer = None
                self.use_tiktoken = False
        else:
            self.tokenizer = None
            self.use_tiktoken = False
    
    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text.
        
        Args:
            text: Text to count tokens for
            
        Returns:
            Approximate token count
        """
        if self.use_tiktoken and self.tokenizer:
            return len(self.tokenizer.encode(text))
        else:
            # Rough approximation: ~4 characters per token for English
            # Adjust for Arabic/multilingual content
            return len(text) // 4
    
    def chunk_document(
        self,
        content: str,
        doc_id: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Chunk]:
        """
        Chunk a document using the configured strategy.
        
        Args:
            content: Document text content
            doc_id: Document identifier
            metadata: Optional metadata to include in chunks
            
        Returns:
            List of Chunk objects
        """
        metadata = metadata or {}
        
        # Validate input
        if not content or not content.strip():
            logger.warning(f"Empty content for document {doc_id}")
            return []
        
        if not doc_id:
            doc_id = f"doc_{hash(content[:100])}"
            logger.warning(f"No doc_id provided, generated: {doc_id}")
        
        try:
            # Choose chunking strategy
            if self.strategy == 'fixed':
                chunks = self._chunk_fixed(content, doc_id, metadata)
            elif self.strategy == 'paragraph':
                chunks = self._chunk_by_paragraph(content, doc_id, metadata)
            elif self.strategy == 'semantic':
                chunks = self._chunk_semantic(content, doc_id, metadata)
            else:
                logger.warning(f"Unknown strategy '{self.strategy}', using semantic")
                chunks = self._chunk_semantic(content, doc_id, metadata)
            
            # Filter out too-small chunks
            chunks = [c for c in chunks if c.token_count >= self.min_chunk_size // 4]
            
            # If no chunks were created, create at least one from the content
            if not chunks and content.strip():
                logger.warning(f"No chunks created for {doc_id}, creating single chunk")
                chunks = [Chunk(
                    chunk_id=f"{doc_id}_chunk_0",
                    content=content.strip()[:self.max_chunk_size * 4],
                    doc_id=doc_id,
                    chunk_index=0,
                    start_char=0,
                    end_char=min(len(content), self.max_chunk_size * 4),
                    token_count=self.count_tokens(content[:self.max_chunk_size * 4]),
                    metadata=metadata.copy(),
                )]
            
            logger.debug(f"Created {len(chunks)} chunks for document {doc_id}")
            
            return chunks
            
        except Exception as e:
            logger.error(f"Chunking failed for {doc_id}: {e}")
            # Return single chunk as fallback
            return [Chunk(
                chunk_id=f"{doc_id}_chunk_0",
                content=content.strip()[:self.max_chunk_size * 4],
                doc_id=doc_id,
                chunk_index=0,
                start_char=0,
                end_char=min(len(content), self.max_chunk_size * 4),
                token_count=self.count_tokens(content[:self.max_chunk_size * 4]),
                metadata={**metadata, 'chunking_error': str(e)},
            )]
    
    def _chunk_fixed(
        self,
        content: str,
        doc_id: str,
        metadata: Dict[str, Any]
    ) -> List[Chunk]:
        """
        Fixed-size chunking with overlap.
        Simple but effective baseline strategy.
        """
        chunks = []
        
        # Calculate character-based chunk size
        # Approximate: 4 chars per token
        char_chunk_size = self.chunk_size * 4
        char_overlap = self.chunk_overlap * 4
        
        start = 0
        chunk_index = 0
        
        while start < len(content):
            end = min(start + char_chunk_size, len(content))
            
            # Try to end at a word boundary
            if end < len(content):
                # Look for space within last 20% of chunk
                space_pos = content.rfind(' ', end - char_chunk_size // 5, end)
                if space_pos > start:
                    end = space_pos
            
            chunk_text = content[start:end].strip()
            
            if chunk_text:
                chunk = Chunk(
                    chunk_id=f"{doc_id}_chunk_{chunk_index}",
                    content=chunk_text,
                    doc_id=doc_id,
                    chunk_index=chunk_index,
                    start_char=start,
                    end_char=end,
                    token_count=self.count_tokens(chunk_text),
                    metadata=metadata.copy(),
                )
                chunks.append(chunk)
                chunk_index += 1
            
            # Move start with overlap
            start = end - char_overlap
            if start <= chunks[-1].start_char if chunks else 0:
                start = end  # Prevent infinite loop
        
        return chunks
    
    def _chunk_by_paragraph(
        self,
        content: str,
        doc_id: str,
        metadata: Dict[str, Any]
    ) -> List[Chunk]:
        """
        Chunk by paragraph boundaries, merging small paragraphs.
        Good for well-structured documents.
        """
        # Split by paragraph (double newlines or multiple newlines)
        paragraphs = re.split(r'\n\s*\n', content)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        
        chunks = []
        current_chunk = ""
        current_start = 0
        chunk_index = 0
        char_pos = 0
        
        for para in paragraphs:
            para_tokens = self.count_tokens(para)
            current_tokens = self.count_tokens(current_chunk)
            
            # If adding this paragraph exceeds limit, save current chunk
            if current_chunk and (current_tokens + para_tokens) > self.chunk_size:
                chunk = Chunk(
                    chunk_id=f"{doc_id}_chunk_{chunk_index}",
                    content=current_chunk.strip(),
                    doc_id=doc_id,
                    chunk_index=chunk_index,
                    start_char=current_start,
                    end_char=char_pos,
                    token_count=current_tokens,
                    metadata=metadata.copy(),
                )
                chunks.append(chunk)
                chunk_index += 1
                current_chunk = ""
                current_start = char_pos
            
            # Add paragraph to current chunk
            if current_chunk:
                current_chunk += "\n\n" + para
            else:
                current_chunk = para
            
            char_pos += len(para) + 2  # +2 for paragraph separator
        
        # Don't forget the last chunk
        if current_chunk.strip():
            chunk = Chunk(
                chunk_id=f"{doc_id}_chunk_{chunk_index}",
                content=current_chunk.strip(),
                doc_id=doc_id,
                chunk_index=chunk_index,
                start_char=current_start,
                end_char=len(content),
                token_count=self.count_tokens(current_chunk),
                metadata=metadata.copy(),
            )
            chunks.append(chunk)
        
        return chunks
    
    def _chunk_semantic(
        self,
        content: str,
        doc_id: str,
        metadata: Dict[str, Any]
    ) -> List[Chunk]:
        """
        Semantic chunking using sentence boundaries.
        Best for maintaining semantic coherence.
        """
        # Get sentences
        sentences = self._split_sentences(content)
        
        if not sentences:
            return self._chunk_fixed(content, doc_id, metadata)
        
        chunks = []
        current_sentences = []
        current_tokens = 0
        current_start = 0
        chunk_index = 0
        char_pos = 0
        
        for sentence in sentences:
            sentence_tokens = self.count_tokens(sentence)
            
            # If single sentence exceeds max, split it
            if sentence_tokens > self.max_chunk_size:
                # Save current chunk first
                if current_sentences:
                    chunk_text = ' '.join(current_sentences)
                    chunk = Chunk(
                        chunk_id=f"{doc_id}_chunk_{chunk_index}",
                        content=chunk_text,
                        doc_id=doc_id,
                        chunk_index=chunk_index,
                        start_char=current_start,
                        end_char=char_pos,
                        token_count=current_tokens,
                        metadata=metadata.copy(),
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                    current_sentences = []
                    current_tokens = 0
                    current_start = char_pos
                
                # Split long sentence using fixed chunking
                sub_chunks = self._chunk_fixed(sentence, f"{doc_id}_long", metadata)
                for sub in sub_chunks:
                    sub.chunk_id = f"{doc_id}_chunk_{chunk_index}"
                    sub.chunk_index = chunk_index
                    sub.start_char += char_pos
                    sub.end_char += char_pos
                    chunks.append(sub)
                    chunk_index += 1
                
                char_pos += len(sentence) + 1
                continue
            
            # If adding sentence exceeds target, save current chunk
            if current_sentences and (current_tokens + sentence_tokens) > self.chunk_size:
                chunk_text = ' '.join(current_sentences)
                chunk = Chunk(
                    chunk_id=f"{doc_id}_chunk_{chunk_index}",
                    content=chunk_text,
                    doc_id=doc_id,
                    chunk_index=chunk_index,
                    start_char=current_start,
                    end_char=char_pos,
                    token_count=current_tokens,
                    metadata=metadata.copy(),
                )
                chunks.append(chunk)
                chunk_index += 1
                
                # Overlap: keep last sentence(s) for context
                overlap_sentences = []
                overlap_tokens = 0
                for s in reversed(current_sentences):
                    s_tokens = self.count_tokens(s)
                    if overlap_tokens + s_tokens <= self.chunk_overlap:
                        overlap_sentences.insert(0, s)
                        overlap_tokens += s_tokens
                    else:
                        break
                
                current_sentences = overlap_sentences
                current_tokens = overlap_tokens
                current_start = char_pos - sum(len(s) + 1 for s in overlap_sentences)
            
            current_sentences.append(sentence)
            current_tokens += sentence_tokens
            char_pos += len(sentence) + 1
        
        # Save final chunk
        if current_sentences:
            chunk_text = ' '.join(current_sentences)
            chunk = Chunk(
                chunk_id=f"{doc_id}_chunk_{chunk_index}",
                content=chunk_text,
                doc_id=doc_id,
                chunk_index=chunk_index,
                start_char=current_start,
                end_char=len(content),
                token_count=self.count_tokens(chunk_text),
                metadata=metadata.copy(),
            )
            chunks.append(chunk)
        
        return chunks
    
    def _split_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences, handling multiple languages.
        """
        if NLTK_AVAILABLE:
            try:
                # NLTK sentence tokenizer works reasonably well for multiple languages
                sentences = sent_tokenize(text)
                return [s.strip() for s in sentences if s.strip()]
            except Exception as e:
                logger.warning(f"NLTK sentence splitting failed: {e}")
        
        # Fallback: simple regex-based splitting
        # Handle Arabic sentence endings too
        sentence_endings = r'(?<=[.!?؟。])\s+'
        sentences = re.split(sentence_endings, text)
        
        return [s.strip() for s in sentences if s.strip()]


def chunk_documents(
    documents: List[Any],  # List of Document objects
    config: Optional[Dict[str, Any]] = None
) -> List[Chunk]:
    """
    Convenience function to chunk multiple documents.
    
    Args:
        documents: List of Document objects
        config: Chunking configuration
        
    Returns:
        List of all Chunk objects
    """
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
    
    logger.info(f"Created {len(all_chunks)} total chunks from {len(documents)} documents")
    
    return all_chunks


if __name__ == "__main__":
    # Test chunking
    test_text = """
    The Tunisian Revolution was an intensive campaign of civil resistance that 
    took place in Tunisia from December 2010 to January 2011. It resulted in the 
    ousting of longtime president Zine El Abidine Ben Ali in January 2011.
    
    The revolution started on December 17, 2010, when Mohamed Bouazizi, a street 
    vendor, set himself on fire in front of a local government building. This act 
    of self-immolation was in response to the confiscation of his wares and the 
    harassment and humiliation inflicted on him by a municipal official.
    
    The protests spread rapidly across the country, leading to clashes with 
    security forces. Ben Ali fled to Saudi Arabia on January 14, 2011, ending 
    his 23-year rule. The revolution inspired similar uprisings across the 
    Arab world, leading to what became known as the Arab Spring.
    
    The Tunisian Revolution is often considered the catalyst for the broader 
    wave of protests and revolutions that swept through the Middle East and 
    North Africa in 2011.
    """
    
    chunker = TextChunker({
        'chunking': {
            'strategy': 'semantic',
            'chunk_size': 200,
            'chunk_overlap': 30,
        }
    })
    
    chunks = chunker.chunk_document(test_text, "test_doc")
    
    print(f"\nCreated {len(chunks)} chunks:")
    for chunk in chunks:
        print(f"\n{'='*60}")
        print(f"Chunk {chunk.chunk_index}: {chunk.token_count} tokens")
        print(f"Content: {chunk.content[:150]}...")
