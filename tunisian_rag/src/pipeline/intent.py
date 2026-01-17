"""
Intent classification module - determines what type of question the user is asking.
"""

import re
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from dataclasses import dataclass
from enum import Enum

# Language detection
from langdetect import detect, LangDetectException

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.utils.logger import get_logger

logger = get_logger("intent")


class IntentType(Enum):
    """Query intent categories."""
    FACTUAL = "factual_question"
    EXPLANATION = "explanation"
    COMPARISON = "comparison"
    TIMELINE = "timeline"
    OPINION = "opinion"
    OFF_TOPIC = "off_topic"
    UNKNOWN = "unknown"


@dataclass
class IntentResult:
    """Result of intent classification."""
    intent: IntentType
    confidence: float
    language: Optional[str]
    should_refuse: bool
    refusal_reason: Optional[str]
    query_entities: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'intent': self.intent.value,
            'confidence': self.confidence,
            'language': self.language,
            'should_refuse': self.should_refuse,
            'refusal_reason': self.refusal_reason,
            'query_entities': self.query_entities,
        }


class IntentClassifier:
    """
    Rule-based intent classifier for RAG queries.
    Optimized for the Tunisian Revolution domain.
    """
    
    # Domain-related keywords in multiple languages
    DOMAIN_KEYWORDS = {
        'en': [
            'tunisia', 'tunisian', 'revolution', 'bouazizi', 'ben ali',
            'sidi bouzid', 'jasmine', 'arab spring', 'protest', 'uprising',
            '2010', '2011', 'democracy', 'dictator', 'regime',
        ],
        'fr': [
            'tunisie', 'tunisien', 'tunisienne', 'révolution', 'bouazizi',
            'ben ali', 'sidi bouzid', 'jasmin', 'printemps arabe',
            'manifestation', 'soulèvement', 'démocratie', 'dictateur',
        ],
        'ar': [
            'تونس', 'تونسي', 'ثورة', 'البوعزيزي', 'بن علي',
            'سيدي بوزيد', 'الياسمين', 'الربيع العربي', 'احتجاج',
            'انتفاضة', 'ديمقراطية',
        ],
    }
    
    # Question type patterns
    FACTUAL_PATTERNS = [
        r'\b(who|what|when|where|which)\b',
        r'\b(qui|quoi|quand|où|quel|quelle)\b',
        r'\b(من|ما|متى|أين|أي)\b',
        r'\b(how many|how much|combien|كم)\b',
    ]
    
    EXPLANATION_PATTERNS = [
        r'\b(why|how|explain|describe)\b',
        r'\b(pourquoi|comment|expliquer|décrire)\b',
        r'\b(لماذا|كيف|اشرح|صف)\b',
    ]
    
    COMPARISON_PATTERNS = [
        r'\b(compare|difference|similar|versus|vs)\b',
        r'\b(comparer|différence|similaire|contre)\b',
        r'\b(قارن|فرق|مشابه|مقابل)\b',
    ]
    
    TIMELINE_PATTERNS = [
        r'\b(timeline|chronolog|sequence|order|before|after)\b',
        r'\b(chronologie|séquence|ordre|avant|après)\b',
        r'\b(تسلسل|ترتيب|قبل|بعد)\b',
    ]
    
    OPINION_PATTERNS = [
        r'\b(opinion|think|believe|should|better|worst)\b',
        r'\b(in your (opinion|view)|what do you think)\b',
        r'\b(avis|penser|croire|devrait|meilleur|pire)\b',
        r'\b(رأي|تعتقد|أفضل|أسوأ)\b',
    ]
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.supported_languages = self.config.get('languages', {}).get('supported', ['ar', 'fr', 'en'])
        
        # Compile regex patterns
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Compile regex patterns for efficiency."""
        self.factual_re = re.compile('|'.join(self.FACTUAL_PATTERNS), re.IGNORECASE)
        self.explanation_re = re.compile('|'.join(self.EXPLANATION_PATTERNS), re.IGNORECASE)
        self.comparison_re = re.compile('|'.join(self.COMPARISON_PATTERNS), re.IGNORECASE)
        self.timeline_re = re.compile('|'.join(self.TIMELINE_PATTERNS), re.IGNORECASE)
        self.opinion_re = re.compile('|'.join(self.OPINION_PATTERNS), re.IGNORECASE)
    
    def classify(self, query: str) -> IntentResult:
        """
        Classify a query's intent.
        
        Args:
            query: User query text
            
        Returns:
            IntentResult with classification details
        """
        # Detect language
        language = self._detect_language(query)
        
        # Extract entities
        entities = self._extract_entities(query, language)
        
        # Check if query is domain-relevant
        is_relevant, relevance_score = self._check_domain_relevance(query, language)
        
        # Check for opinion-seeking (should refuse)
        is_opinion = bool(self.opinion_re.search(query))
        
        if is_opinion:
            return IntentResult(
                intent=IntentType.OPINION,
                confidence=0.8,
                language=language,
                should_refuse=True,
                refusal_reason="I can provide factual information about the Tunisian Revolution, but I cannot give personal opinions.",
                query_entities=entities,
            )
        
        if not is_relevant:
            return IntentResult(
                intent=IntentType.OFF_TOPIC,
                confidence=1.0 - relevance_score,
                language=language,
                should_refuse=True,
                refusal_reason="This question doesn't appear to be related to the Tunisian Revolution. I specialize in this topic only.",
                query_entities=entities,
            )
        
        # Classify intent type
        intent, confidence = self._classify_intent_type(query)
        
        return IntentResult(
            intent=intent,
            confidence=confidence,
            language=language,
            should_refuse=False,
            refusal_reason=None,
            query_entities=entities,
        )
    
    def _detect_language(self, text: str) -> Optional[str]:
        """Detect query language with fallback for uncertain detections."""
        # First check for Arabic characters (most reliable)
        arabic_pattern = re.compile(r'[\u0600-\u06FF]')
        if arabic_pattern.search(text):
            return 'ar'
        
        # Check for French-specific patterns
        french_patterns = [
            r'\b(qu\'|l\'|d\'|n\'|c\'|j\')\b',
            r'\b(le|la|les|un|une|des)\b',
            r'\b(est|sont|était|ont|avec)\b',
            r'[àâäéèêëîïôùûüç]',
        ]
        for pattern in french_patterns:
            if re.search(pattern, text.lower()):
                return 'fr'
        
        try:
            detected = detect(text)
            # Map to supported languages
            lang_map = {'ar': 'ar', 'fr': 'fr', 'en': 'en'}
            
            # If detected language is not in our map, default to English
            # (most queries in Latin script about this topic are English)
            if detected not in lang_map:
                # Check if it looks like English (has common English words)
                english_indicators = ['the', 'is', 'was', 'who', 'what', 'when', 'where', 'how', 'why']
                if any(word in text.lower().split() for word in english_indicators):
                    return 'en'
                return 'en'  # Default fallback
                
            return lang_map.get(detected, 'en')
        except LangDetectException:
            return 'en'  # Default to English
    
    def _check_domain_relevance(self, query: str, language: Optional[str]) -> Tuple[bool, float]:
        """Check if query is relevant to Tunisian Revolution domain."""
        query_lower = query.lower()
        
        # Check all languages for keywords
        total_matches = 0
        for lang, keywords in self.DOMAIN_KEYWORDS.items():
            for keyword in keywords:
                if keyword.lower() in query_lower:
                    total_matches += 1
        
        # Calculate relevance score
        relevance = min(total_matches / 3, 1.0)  # 3+ keywords = fully relevant
        
        # If very short query, be lenient
        if len(query.split()) <= 3:
            relevance = max(relevance, 0.3)
        
        return relevance >= 0.2, relevance
    
    def _extract_entities(self, query: str, language: Optional[str]) -> List[str]:
        """Extract potential entities from query."""
        entities = []
        query_lower = query.lower()
        
        # Named entities related to the revolution
        key_entities = {
            'bouazizi': 'Mohamed Bouazizi',
            'البوعزيزي': 'Mohamed Bouazizi',
            'ben ali': 'Ben Ali',
            'بن علي': 'Ben Ali',
            'sidi bouzid': 'Sidi Bouzid',
            'سيدي بوزيد': 'Sidi Bouzid',
            'tunisia': 'Tunisia',
            'تونس': 'Tunisia',
            'tunisie': 'Tunisia',
        }
        
        for pattern, entity in key_entities.items():
            if pattern in query_lower:
                if entity not in entities:
                    entities.append(entity)
        
        # Extract dates
        date_pattern = r'\b(20[01]\d|january|février|ديسمبر|2010|2011)\b'
        dates = re.findall(date_pattern, query_lower)
        entities.extend([d for d in dates if d not in entities])
        
        return entities
    
    def _classify_intent_type(self, query: str) -> Tuple[IntentType, float]:
        """Classify the type of question."""
        scores = {
            IntentType.FACTUAL: 0.0,
            IntentType.EXPLANATION: 0.0,
            IntentType.COMPARISON: 0.0,
            IntentType.TIMELINE: 0.0,
        }
        
        if self.factual_re.search(query):
            scores[IntentType.FACTUAL] = 0.8
        
        if self.explanation_re.search(query):
            scores[IntentType.EXPLANATION] = 0.8
        
        if self.comparison_re.search(query):
            scores[IntentType.COMPARISON] = 0.9
        
        if self.timeline_re.search(query):
            scores[IntentType.TIMELINE] = 0.9
        
        # Find best match
        best_intent = max(scores, key=scores.get)
        best_score = scores[best_intent]
        
        if best_score == 0:
            # Default to factual for plain statements/questions
            return IntentType.FACTUAL, 0.5
        
        return best_intent, best_score
    
    def get_routing_suggestion(self, intent_result: IntentResult) -> Dict[str, Any]:
        """
        Get suggestions for how to handle this query.
        
        Returns:
            Dictionary with retrieval and generation suggestions
        """
        # For multilingual content, don't strictly filter by language
        # This allows finding relevant content in any language
        use_lang_filter = False
        
        suggestions = {
            'should_proceed': not intent_result.should_refuse,
            'retrieval_top_k': 5,
            'use_language_filter': use_lang_filter,
            'preferred_language': None,  # Don't filter by language by default
            'response_style': 'factual',
        }
        
        if intent_result.intent == IntentType.EXPLANATION:
            suggestions['retrieval_top_k'] = 7
            suggestions['response_style'] = 'detailed'
            
        elif intent_result.intent == IntentType.TIMELINE:
            suggestions['retrieval_top_k'] = 10
            suggestions['response_style'] = 'chronological'
            
        elif intent_result.intent == IntentType.COMPARISON:
            suggestions['retrieval_top_k'] = 8
            suggestions['response_style'] = 'comparative'
        
        return suggestions


if __name__ == "__main__":
    # Test intent classification
    
    classifier = IntentClassifier()
    
    test_queries = [
        "When did the Tunisian Revolution start?",
        "Who was Mohamed Bouazizi?",
        "Why did Ben Ali flee Tunisia?",
        "Compare the Tunisian and Egyptian revolutions",
        "What is the timeline of events in 2011?",
        "What's your opinion on the revolution?",
        "How to make pizza?",  # Off-topic
        "متى بدأت الثورة التونسية؟",
        "Pourquoi Ben Ali a-t-il fui la Tunisie?",
    ]
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        
        result = classifier.classify(query)
        
        print(f"Intent: {result.intent.value}")
        print(f"Confidence: {result.confidence:.2f}")
        print(f"Language: {result.language}")
        print(f"Should refuse: {result.should_refuse}")
        if result.refusal_reason:
            print(f"Reason: {result.refusal_reason}")
        print(f"Entities: {result.query_entities}")
