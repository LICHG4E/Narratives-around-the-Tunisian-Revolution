"""
LLM generator module - generates answers using LM Studio, Ollama, or a mock model.
"""

import re
from typing import Dict, List, Optional, Any, Generator
from pathlib import Path
from dataclasses import dataclass, field
import json

# Ollama client
try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

# OpenAI client for LM Studio
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

# HTTP client for direct API calls
import httpx

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.utils.logger import get_logger, Timer

logger = get_logger("llm")


@dataclass
class LLMResponse:
    """Structured LLM response."""
    answer: str
    sources_cited: List[str] = field(default_factory=list)
    confidence: float = 0.0
    model_used: str = ""
    tokens_used: int = 0
    raw_response: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'answer': self.answer,
            'sources_cited': self.sources_cited,
            'confidence': self.confidence,
            'model_used': self.model_used,
            'tokens_used': self.tokens_used,
        }


class LMStudioGenerator:
    """LLM generator using LM Studio's OpenAI-compatible API."""
    
    SYSTEM_PROMPT = """You are a helpful assistant answering questions about the Tunisian Revolution (2010-2011).
Answer based ONLY on the provided context. Be concise and accurate.
If the context doesn't have the answer, say "I don't have enough information."
Answer in the same language as the question."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        llm_config = self.config.get('llm', {})
        
        self.base_url = llm_config.get('base_url', 'http://localhost:1234/v1')
        self.model_name = llm_config.get('model_name', 'saka-14b-i1')
        self.temperature = llm_config.get('temperature', 0.7)
        self.max_tokens = llm_config.get('max_tokens', 512)
        
        # Initialize client
        self.client = None
        self._init_client()
    
    def _init_client(self):
        """Initialize the OpenAI client for LM Studio."""
        if OPENAI_AVAILABLE:
            try:
                self.client = OpenAI(base_url=self.base_url, api_key="lm-studio")
                logger.info(f"Connected to LM Studio at {self.base_url}")
            except Exception as e:
                logger.warning(f"Failed to init LM Studio client: {e}")
                self.client = None
        else:
            logger.warning("OpenAI package not available, using HTTP")
    
    def generate(
        self,
        query: str,
        context_chunks: List[Dict[str, Any]],
        system_prompt: Optional[str] = None,
        stream: bool = False
    ) -> LLMResponse:
        """Generate answer using LM Studio."""
        
        # Format context
        context_str = self._format_context(context_chunks)
        system = system_prompt or self.SYSTEM_PROMPT
        
        user_message = f"""Context:
{context_str}

Question: {query}

Answer the question based on the context above."""

        try:
            if self.client:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user_message}
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                answer = response.choices[0].message.content
                tokens = response.usage.total_tokens if response.usage else 0
            else:
                answer = self._generate_http(system, user_message)
                tokens = len(answer.split())
            
            # Parse sources from answer
            sources = self._extract_sources(answer, context_chunks)
            
            return LLMResponse(
                answer=answer.strip(),
                sources_cited=sources,
                confidence=0.8,
                model_used=self.model_name,
                tokens_used=tokens,
                raw_response=answer,
            )
            
        except Exception as e:
            logger.error(f"LM Studio generation failed: {e}")
            return LLMResponse(
                answer=f"Error generating response: {str(e)}",
                confidence=0.0,
                model_used=self.model_name,
            )
    
    def _generate_http(self, system: str, user_message: str) -> str:
        """Generate using direct HTTP API call."""
        url = f"{self.base_url}/chat/completions"
        
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_message},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        
        with httpx.Client(timeout=120.0) as client:
            response = client.post(url, json=payload)
            response.raise_for_status()
            result = response.json()
            return result['choices'][0]['message']['content']
    
    def _format_context(self, chunks: List[Dict[str, Any]]) -> str:
        """Format context chunks for the prompt."""
        parts = []
        for i, chunk in enumerate(chunks[:5]):  # Limit to 5 chunks
            content = chunk.get('content', '')[:800]  # Limit each chunk
            source = chunk.get('metadata', {}).get('title', f'Source {i+1}')
            parts.append(f"[{source}]: {content}")
        return "\n\n".join(parts)
    
    def _extract_sources(self, answer: str, chunks: List[Dict[str, Any]]) -> List[str]:
        """Extract source IDs mentioned in the answer."""
        sources = []
        for chunk in chunks[:3]:
            chunk_id = chunk.get('chunk_id', '')
            if chunk_id:
                sources.append(chunk_id)
        return sources
    
    def is_available(self) -> bool:
        """Check if LM Studio is available."""
        try:
            with httpx.Client(timeout=5.0) as client:
                response = client.get(f"{self.base_url.replace('/v1', '')}/v1/models")
                return response.status_code == 200
        except:
            return False


class LLMGenerator:
    """
    LLM-based answer generator using Ollama.
    Designed for RAG-style question answering.
    """
    
    # System prompt for RAG
    SYSTEM_PROMPT = """You are a helpful assistant specializing in the Tunisian Revolution (2010-2011).
You answer questions based ONLY on the provided context. Follow these rules:

1. Answer based on the provided sources only
2. If the context doesn't contain the answer, say "I don't have enough information to answer this question based on the available sources."
3. Always cite which source(s) you used (by their IDs)
4. Keep answers concise but informative
5. Support Arabic, French, and English queries
6. Never make up facts - stick to what's in the context

Response format:
- Start with your answer
- End with "Sources: [source IDs used]"
"""

    # Alternative lightweight prompt
    SIMPLE_PROMPT = """Answer the question using ONLY the provided context. 
If you can't answer from the context, say so. Be concise. Cite sources."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        
        # LLM settings
        llm_config = self.config.get('llm', {})
        self.provider = llm_config.get('provider', 'ollama')
        self.model_name = llm_config.get('model_name', 'phi3:mini')
        self.base_url = llm_config.get('base_url', 'http://localhost:11434')
        self.temperature = llm_config.get('temperature', 0.3)
        self.max_tokens = llm_config.get('max_tokens', 1024)
        self.context_window = llm_config.get('context_window', 4096)
        
        # Initialize client
        self.client = None
        self._init_client()
    
    def _init_client(self):
        """Initialize the LLM client."""
        if self.provider == 'ollama':
            if OLLAMA_AVAILABLE:
                try:
                    self.client = ollama.Client(host=self.base_url)
                    # Test connection
                    self.client.list()
                    logger.info(f"Connected to Ollama at {self.base_url}")
                except Exception as e:
                    logger.warning(f"Ollama client failed, using HTTP: {e}")
                    self.client = None
            else:
                logger.info("Ollama package not available, using HTTP API")
                self.client = None
    
    def generate(
        self,
        query: str,
        context_chunks: List[Dict[str, Any]],
        system_prompt: Optional[str] = None,
        stream: bool = False
    ) -> LLMResponse:
        """
        Generate an answer using the LLM with RAG context.
        
        Args:
            query: User's question
            context_chunks: Retrieved context chunks
            system_prompt: Override system prompt
            stream: Whether to stream the response
            
        Returns:
            LLMResponse with answer and metadata
        """
        # Build context string
        context_str = self._format_context(context_chunks)
        
        # Build prompt
        system = system_prompt or self.SYSTEM_PROMPT
        user_message = self._build_user_prompt(query, context_str)
        
        # Estimate tokens and truncate if needed
        estimated_tokens = len(system.split()) + len(user_message.split())
        if estimated_tokens > self.context_window * 0.8:
            logger.warning("Context may be too long, truncating...")
            context_str = self._truncate_context(context_chunks, self.context_window // 2)
            user_message = self._build_user_prompt(query, context_str)
        
        # Generate response
        with Timer(f"LLM generation ({self.model_name})", logger):
            if stream:
                response_text = self._generate_streaming(system, user_message)
            else:
                response_text = self._generate_sync(system, user_message)
        
        # Parse response
        answer, sources = self._parse_response(response_text)
        
        # Estimate confidence based on source citation
        confidence = self._estimate_confidence(answer, sources, context_chunks)
        
        return LLMResponse(
            answer=answer,
            sources_cited=sources,
            confidence=confidence,
            model_used=self.model_name,
            tokens_used=len(response_text.split()),  # Rough estimate
            raw_response=response_text,
        )
    
    def _format_context(self, chunks: List[Dict[str, Any]]) -> str:
        """Format context chunks for the prompt."""
        context_parts = []
        
        for i, chunk in enumerate(chunks):
            chunk_id = chunk.get('chunk_id', f'source_{i+1}')
            content = chunk.get('content', '')
            metadata = chunk.get('metadata', {})
            
            # Format with source info
            source_info = metadata.get('title', metadata.get('source_path', 'Unknown'))
            lang = metadata.get('language', 'unknown')
            
            context_parts.append(
                f"[Source: {chunk_id}] ({lang})\n"
                f"From: {source_info}\n"
                f"{content}\n"
            )
        
        return "\n---\n".join(context_parts)
    
    def _truncate_context(self, chunks: List[Dict[str, Any]], max_words: int) -> str:
        """Truncate context to fit within token limits."""
        context_parts = []
        total_words = 0
        
        for chunk in chunks:
            content = chunk.get('content', '')
            chunk_words = len(content.split())
            
            if total_words + chunk_words > max_words:
                # Truncate this chunk
                remaining = max_words - total_words
                truncated = ' '.join(content.split()[:remaining]) + "..."
                context_parts.append(truncated)
                break
            
            context_parts.append(content)
            total_words += chunk_words
        
        return "\n\n".join(context_parts)
    
    def _build_user_prompt(self, query: str, context: str) -> str:
        """Build the user message with context and query."""
        return f"""Context:
{context}

Question: {query}

Answer the question based on the context above. If the information isn't in the context, say so."""
    
    def _generate_sync(self, system: str, user_message: str) -> str:
        """Generate response synchronously with error handling."""
        if self.client:
            # Use Ollama client
            try:
                response = self.client.chat(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user_message},
                    ],
                    options={
                        "temperature": self.temperature,
                        "num_predict": self.max_tokens,
                    }
                )
                return response['message']['content']
            except Exception as e:
                logger.warning(f"Ollama client error, trying HTTP: {e}")
        
        # Fallback to HTTP API
        try:
            return self._generate_http(system, user_message)
        except Exception as e:
            logger.error(f"All LLM generation methods failed: {e}")
            return "I encountered an error while generating a response. Please try again."
    
    def _generate_http(self, system: str, user_message: str) -> str:
        """Generate using direct HTTP API call with robust error handling."""
        url = f"{self.base_url}/api/chat"
        
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_message},
            ],
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            }
        }
        
        try:
            with httpx.Client(timeout=120.0) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
                
                result = response.json()
                content = result.get('message', {}).get('content', '')
                if not content:
                    logger.warning("Empty response from LLM")
                    return "The model returned an empty response. Please try again."
                return content
                
        except httpx.TimeoutException:
            logger.error("LLM request timed out")
            raise RuntimeError("Request timed out. The LLM server may be overloaded.")
        except httpx.ConnectError:
            logger.error(f"Cannot connect to LLM at {self.base_url}")
            raise RuntimeError(f"Cannot connect to LLM server at {self.base_url}. Is Ollama running?")
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error: {e.response.status_code}")
            raise RuntimeError(f"LLM server returned error {e.response.status_code}")
        except Exception as e:
            logger.error(f"HTTP API error: {e}")
            raise RuntimeError(f"Error generating response: {str(e)}")
    
    def _generate_streaming(self, system: str, user_message: str) -> str:
        """Generate with streaming (returns full text)."""
        # For simplicity, use sync for now
        # Could be enhanced for real-time streaming
        return self._generate_sync(system, user_message)
    
    def _parse_response(self, response: str) -> tuple[str, List[str]]:
        """Parse the response to extract answer and sources."""
        # Look for sources pattern
        sources = []
        answer = response
        
        # Pattern: "Sources: [source1, source2]" or "Sources: source1, source2"
        source_patterns = [
            r'Sources?:\s*\[([^\]]+)\]',
            r'Sources?:\s*([^\n]+)',
        ]
        
        for pattern in source_patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                source_text = match.group(1)
                # Extract individual sources
                sources = [s.strip() for s in re.split(r'[,;]', source_text) if s.strip()]
                # Remove source line from answer
                answer = response[:match.start()].strip()
                break
        
        return answer, sources
    
    def _estimate_confidence(
        self,
        answer: str,
        sources: List[str],
        context_chunks: List[Dict[str, Any]]
    ) -> float:
        """
        Estimate confidence in the answer.
        Higher if sources are cited and answer seems grounded.
        """
        confidence = 0.5  # Base confidence
        
        # Boost if sources are cited
        if sources:
            confidence += 0.2
            
            # Extra boost if sources match provided chunks
            chunk_ids = {c.get('chunk_id', '') for c in context_chunks}
            matched = sum(1 for s in sources if s in chunk_ids)
            confidence += min(0.2, matched * 0.05)
        
        # Reduce if answer indicates uncertainty
        uncertainty_phrases = [
            "i don't have enough information",
            "not in the context",
            "cannot answer",
            "unable to find",
            "no information",
        ]
        
        answer_lower = answer.lower()
        for phrase in uncertainty_phrases:
            if phrase in answer_lower:
                confidence = 0.2
                break
        
        return min(confidence, 1.0)
    
    def is_available(self) -> bool:
        """Check if the LLM service is available."""
        try:
            if self.client:
                self.client.list()
                return True
            else:
                # Check via HTTP
                with httpx.Client(timeout=5.0) as client:
                    response = client.get(f"{self.base_url}/api/tags")
                    return response.status_code == 200
        except:
            return False
    
    def list_models(self) -> List[str]:
        """List available models."""
        try:
            if self.client:
                result = self.client.list()
                return [m['name'] for m in result.get('models', [])]
            else:
                with httpx.Client(timeout=10.0) as client:
                    response = client.get(f"{self.base_url}/api/tags")
                    result = response.json()
                    return [m['name'] for m in result.get('models', [])]
        except Exception as e:
            logger.error(f"Error listing models: {e}")
            return []


class MockLLMGenerator(LLMGenerator):
    """
    Mock LLM generator for testing without a real LLM.
    Extracts relevant sentences from context to answer questions.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.model_name = "mock-model"
    
    def generate(
        self,
        query: str,
        context_chunks: List[Dict[str, Any]],
        system_prompt: Optional[str] = None,
        stream: bool = False
    ) -> LLMResponse:
        """Generate a response by extracting relevant sentences from context."""
        if not context_chunks:
            return LLMResponse(
                answer="I don't have enough information to answer this question.",
                sources_cited=[],
                confidence=0.2,
                model_used="mock-model",
            )
        
        query_lower = query.lower()
        
        # Combine all context
        all_text = ""
        sources = []
        for chunk in context_chunks[:3]:  # Use top 3 chunks
            all_text += chunk.get('content', '') + " "
            sources.append(chunk.get('chunk_id', 'unknown'))
        
        # Split into sentences
        sentences = re.split(r'[.!?]+', all_text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
        
        # Find relevant sentences based on query keywords
        query_words = set(query_lower.split())
        # Add some common question words to ignore
        ignore_words = {'what', 'when', 'where', 'who', 'why', 'how', 'is', 'was', 'the', 'a', 'an', 
                       'did', 'does', 'do', 'tell', 'me', 'about', 'quand', 'où', 'qui', 'quoi',
                       'متى', 'أين', 'من', 'ما', 'كيف', 'لماذا'}
        query_words = query_words - ignore_words
        
        # Score sentences by relevance
        scored_sentences = []
        for sent in sentences:
            sent_lower = sent.lower()
            score = sum(1 for word in query_words if word in sent_lower)
            # Boost for key terms
            if 'bouazizi' in query_lower and 'bouazizi' in sent_lower:
                score += 3
            if 'revolution' in query_lower and ('revolution' in sent_lower or 'ثورة' in sent):
                score += 2
            if ('when' in query_lower or 'متى' in query_lower or 'quand' in query_lower) and re.search(r'\d{4}', sent):
                score += 2
            if ('where' in query_lower or 'أين' in query_lower or 'où' in query_lower) and any(place in sent_lower for place in ['tunisia', 'sidi bouzid', 'tunis', 'تونس']):
                score += 2
            if score > 0:
                scored_sentences.append((score, sent))
        
        # Sort by score and take top sentences
        scored_sentences.sort(reverse=True, key=lambda x: x[0])
        
        if scored_sentences:
            # Take top 2-3 relevant sentences
            top_sentences = [s[1] for s in scored_sentences[:3]]
            answer = ". ".join(top_sentences)
            if not answer.endswith('.'):
                answer += "."
        else:
            # Fallback: use first meaningful sentences from context
            answer = ". ".join(sentences[:2]) if sentences else "No relevant information found."
            if not answer.endswith('.'):
                answer += "."
        
        return LLMResponse(
            answer=answer,
            sources_cited=sources[:2],
            confidence=0.7 if scored_sentences else 0.4,
            model_used="mock-model",
        )
    
    def is_available(self) -> bool:
        return True


if __name__ == "__main__":
    # Test LLM generator
    
    generator = LLMGenerator()
    
    print(f"Model: {generator.model_name}")
    print(f"Available: {generator.is_available()}")
    print(f"Models: {generator.list_models()}")
    
    if generator.is_available():
        # Test generation
        test_context = [
            {
                'chunk_id': 'wiki_rev_1',
                'content': 'The Tunisian Revolution began on December 17, 2010, when Mohamed Bouazizi set himself on fire in Sidi Bouzid.',
                'metadata': {'language': 'en', 'title': 'Wikipedia - Tunisian Revolution'}
            },
            {
                'chunk_id': 'news_1',
                'content': 'Ben Ali fled Tunisia on January 14, 2011, ending 23 years of authoritarian rule.',
                'metadata': {'language': 'en', 'title': 'News Article'}
            }
        ]
        
        response = generator.generate(
            query="When did the Tunisian Revolution start?",
            context_chunks=test_context,
        )
        
        print(f"\n{'='*60}")
        print(f"Answer: {response.answer}")
        print(f"Sources: {response.sources_cited}")
        print(f"Confidence: {response.confidence:.2f}")
    else:
        print("\nOllama not available. Make sure it's running:")
        print("  ollama serve")
        print("  ollama pull phi3:mini")
