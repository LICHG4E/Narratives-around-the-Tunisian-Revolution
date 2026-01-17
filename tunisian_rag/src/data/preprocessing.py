"""
Text preprocessing module for cleaning documents.
Handles Arabic, French, and English text.
"""

import re
import unicodedata
from typing import Dict, List, Optional, Any, Tuple
from html import unescape
from dataclasses import dataclass

# Text fixing
try:
    import ftfy
    FTFY_AVAILABLE = True
except ImportError:
    FTFY_AVAILABLE = False

# Local imports
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.utils.logger import get_logger

logger = get_logger("preprocessing")


@dataclass
class PreprocessingStats:
    """Statistics about preprocessing operations."""
    original_length: int = 0
    final_length: int = 0
    lines_removed: int = 0
    urls_removed: int = 0
    references_removed: int = 0
    wiki_artifacts_removed: int = 0
    
    @property
    def compression_ratio(self) -> float:
        if self.original_length == 0:
            return 0.0
        return 1 - (self.final_length / self.original_length)


class TextPreprocessor:
    """Cleans and normalizes text for the RAG pipeline."""
    
    # Arabic patterns
    
    ARABIC_DIACRITICS = re.compile(r'[\u064B-\u065F\u0670]')
    
    # Arabic tatweel (kashida) - elongation character
    ARABIC_TATWEEL = re.compile(r'\u0640')
    
    # Common Arabic letter normalizations
    ARABIC_ALEF_VARIANTS = re.compile(r'[إأآا]')
    ARABIC_YEH_VARIANTS = re.compile(r'[يى]')
    ARABIC_TEH_MARBUTA = re.compile(r'ة')
    
    # Arabic Wikipedia edit markers
    ARABIC_WIKI_EDIT = re.compile(r'\[عدل\]')
    
    # Arabic Wikipedia navigation
    ARABIC_WIKI_NAV = re.compile(
        r'(انتقل إلى المحتوى|'
        r'من ويكيبيديا،? الموسوعة الحرة|'
        r'تعديل مصدري - تعديل|'
        r'المقالة الرئيسة:|'
        r'انظر أيضا\[عدل\]|'
        r'مراجع\[عدل\]|'
        r'وصلات خارجية\[عدل\])',
        re.IGNORECASE
    )
    
    # French patterns
    FRENCH_LIGATURES = {
        'œ': 'oe',
        'Œ': 'OE',
        'æ': 'ae',
        'Æ': 'AE',
    }
    
    # French Wikipedia patterns
    FRENCH_WIKI_EDIT = re.compile(r'\[modifier \| modifier le code\]|\[modifier\]')
    
    FRENCH_WIKI_NAV = re.compile(
        r'(Aller au contenu|'
        r'Un article de Wikipédia,? l\'encyclopédie libre|'
        r'Article détaillé\s*:|'
        r'Articles connexes|'
        r'Notes et références|'
        r'Liens externes)',
        re.IGNORECASE
    )
    
    # English patterns
    ENGLISH_WIKI_EDIT = re.compile(r'\[edit\]')
    
    ENGLISH_WIKI_NAV = re.compile(
        r'(From Wikipedia,? the free encyclopedia|'
        r'Jump to navigation|'
        r'Jump to search|'
        r'See also|'
        r'References|'
        r'External links|'
        r'Further reading)',
        re.IGNORECASE
    )
    
    # Common patterns
    
    WIKI_CITATIONS = re.compile(r'\[\d+\]')
    
    # Wikipedia template markers
    WIKI_TEMPLATES = re.compile(r'\{\{[^}]+\}\}')
    
    # Wikipedia categories and interwiki links
    WIKI_CATEGORIES = re.compile(r'\[\[(?:Category|التصنيف|Catégorie):[^\]]+\]\]', re.IGNORECASE)
    
    # Image/File references
    WIKI_FILES = re.compile(r'\[\[(?:File|Image|ملف|Fichier):[^\]]+\]\]', re.IGNORECASE)
    
    # Broken wiki references
    WIKI_BROKEN_REFS = re.compile(
        r'نسخة محفوظة.*?على موقع واي باك مشين\.|'
        r'\|url= بحاجة لعنوان|'
        r'والوسيط \|title\|.*?غير موجود|'
        r'\(من ويكي بيانات\)|'
        r'\[وصلة مكسورة\]|'
        r'\(مساعدة\)',
        re.IGNORECASE
    )
    
    # News website artifacts
    NEWS_ARTIFACTS = re.compile(
        r'(Published\s*On\s*\d+.*?\d+|'
        r'Share\s*facebook\s*twitter|'
        r'whatsapp\s*copylink\s*Save|'
        r'Advertisement|'
        r'Click here to share|'
        r'More posts|'
        r'Leave a Reply|'
        r'Your email address will not be published|'
        r'Most read|'
        r'Top stories|'
        r'Elsewhere on the BBC|'
        r'aj-logo)',
        re.IGNORECASE
    )
    
    # Social media share buttons
    SOCIAL_SHARE = re.compile(
        r'\d*\s*Share|'
        r'facebook|twitter|whatsapp|linkedin|pinterest|reddit',
        re.IGNORECASE
    )
    
    # URLs
    URL_PATTERN = re.compile(r'https?://\S+|www\.\S+')
    
    # Email addresses
    EMAIL_PATTERN = re.compile(r'\S+@\S+\.\S+')
    
    # =========================================================================
    # METADATA DETECTION PATTERNS
    # =========================================================================
    
    # Wikipedia infobox-like lines (key: value pairs)
    INFOBOX_PATTERN = re.compile(
        r'^[\u0600-\u06FF\w\s]{1,30}\s*$|'  # Short Arabic labels
        r'^[A-Za-zÀ-ÿ\s]{1,30}\s*$',  # Short Latin labels
        re.MULTILINE
    )
    
    # Lines that are just numbers or dates
    JUST_DATA_PATTERN = re.compile(
        r'^\d{1,4}[/-]\d{1,2}[/-]\d{2,4}\s*$|'
        r'^\d+\s+\w+\s+\d{4}\s*$|'
        r'^\(\d{4}(?:-\d{2}-\d{2})?\)\s*$',
        re.MULTILINE
    )
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        
        # Preprocessing options
        self.do_normalize_unicode = self.config.get('normalize_unicode', True)
        self.do_remove_arabic_diacritics = self.config.get('remove_arabic_diacritics', True)
        self.do_normalize_arabic = self.config.get('normalize_arabic', True)
        self.do_fix_encoding = self.config.get('fix_encoding', True)
        self.do_remove_urls = self.config.get('remove_urls', True)
        self.do_remove_emails = self.config.get('remove_emails', True)
        self.do_normalize_whitespace = self.config.get('normalize_whitespace', True)
        self.do_remove_wiki_markup = self.config.get('remove_wiki_markup', True)
        self.do_remove_news_artifacts = self.config.get('remove_news_artifacts', True)
        self.min_line_length = self.config.get('min_line_length', 3)
        self.min_word_count = self.config.get('min_word_count', 2)
        
        # Stats tracking
        self._last_stats = PreprocessingStats()
    
    def preprocess(self, text: str, language: Optional[str] = None) -> str:
        """
        Main preprocessing function.
        
        Args:
            text: Raw text to preprocess
            language: Language code (ar, fr, en) for language-specific processing
            
        Returns:
            Preprocessed text
        """
        if not text:
            return ""
        
        # Initialize stats
        self._last_stats = PreprocessingStats(original_length=len(text))
        
        try:
            # Fix encoding issues first
            if self.do_fix_encoding and FTFY_AVAILABLE:
                text = ftfy.fix_text(text)
            
            # Decode HTML entities
            text = unescape(text)
            
            # Unicode normalization (NFC form)
            if self.do_normalize_unicode:
                text = self.normalize_unicode(text)
            
            # Remove source URL line (common at start of scraped content)
            text = self._remove_source_line(text)
            
            # Remove Wikipedia markup
            if self.do_remove_wiki_markup:
                text = self._remove_wiki_markup(text, language)
            
            # Remove news website artifacts
            if self.do_remove_news_artifacts:
                text = self._remove_news_artifacts(text)
            
            # Language-specific preprocessing
            if language == 'ar':
                text = self._preprocess_arabic(text)
            elif language == 'fr':
                text = self._preprocess_french(text)
            elif language == 'en':
                text = self._preprocess_english(text)
            else:
                # Auto-detect and apply all relevant cleaning
                text = self._preprocess_multilingual(text)
            
            # General cleaning
            text = self._general_cleaning(text)
            
            # Remove low-quality lines
            text = self._filter_low_quality_lines(text)
            
            # Whitespace normalization
            if self.do_normalize_whitespace:
                text = self._normalize_whitespace(text)
            
            self._last_stats.final_length = len(text.strip())
            
            return text.strip()
            
        except Exception as e:
            logger.error(f"Preprocessing error: {e}")
            # Return original text on error
            return text.strip()
    
    def normalize_unicode(self, text: str) -> str:
        """Normalize Unicode to NFC form."""
        return unicodedata.normalize('NFC', text)
    
    def _remove_source_line(self, text: str) -> str:
        """Remove 'Source: URL' line commonly at start of scraped content."""
        lines = text.split('\n')
        if lines and lines[0].strip().startswith('Source:'):
            return '\n'.join(lines[1:])
        return text
    
    def _remove_wiki_markup(self, text: str, language: Optional[str] = None) -> str:
        """Remove Wikipedia-specific markup and artifacts."""
        original_len = len(text)
        
        # Remove citations [1], [2], etc.
        text = self.WIKI_CITATIONS.sub('', text)
        
        # Remove templates {{...}}
        text = self.WIKI_TEMPLATES.sub('', text)
        
        # Remove category links
        text = self.WIKI_CATEGORIES.sub('', text)
        
        # Remove file/image references
        text = self.WIKI_FILES.sub('', text)
        
        # Remove broken references
        text = self.WIKI_BROKEN_REFS.sub('', text)
        
        # Language-specific edit markers
        text = self.ARABIC_WIKI_EDIT.sub('', text)
        text = self.FRENCH_WIKI_EDIT.sub('', text)
        text = self.ENGLISH_WIKI_EDIT.sub('', text)
        
        # Language-specific navigation
        text = self.ARABIC_WIKI_NAV.sub('', text)
        text = self.FRENCH_WIKI_NAV.sub('', text)
        text = self.ENGLISH_WIKI_NAV.sub('', text)
        
        self._last_stats.wiki_artifacts_removed = original_len - len(text)
        
        return text
    
    def _remove_news_artifacts(self, text: str) -> str:
        """Remove news website navigation and social sharing artifacts."""
        text = self.NEWS_ARTIFACTS.sub('', text)
        
        # Remove lines that are just social share buttons
        lines = text.split('\n')
        cleaned_lines = []
        for line in lines:
            stripped = line.strip().lower()
            # Skip lines that are just social media names
            if stripped in ['facebook', 'twitter', 'whatsapp', 'share', 'linkedin']:
                continue
            # Skip "X viewing" or "Xk viewing" patterns
            if re.match(r'^\d+k?\s*viewing$', stripped):
                continue
            cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    def _preprocess_arabic(self, text: str) -> str:
        """Arabic-specific preprocessing."""
        
        # Remove diacritics (tashkeel)
        if self.do_remove_arabic_diacritics:
            text = self.remove_arabic_diacritics(text)
        
        # Remove tatweel
        text = self.ARABIC_TATWEEL.sub('', text)
        
        # Normalize Arabic letters
        if self.do_normalize_arabic:
            # Normalize alef variants to bare alef
            text = self.ARABIC_ALEF_VARIANTS.sub('ا', text)
            # Normalize yeh variants
            text = self.ARABIC_YEH_VARIANTS.sub('ي', text)
        
        return text
    
    def _preprocess_french(self, text: str) -> str:
        """French-specific preprocessing."""
        
        # Expand ligatures
        for ligature, expansion in self.FRENCH_LIGATURES.items():
            text = text.replace(ligature, expansion)
        
        return text
    
    def _preprocess_english(self, text: str) -> str:
        """English-specific preprocessing."""
        # English requires minimal preprocessing
        return text
    
    def _preprocess_multilingual(self, text: str) -> str:
        """Apply relevant preprocessing for mixed-language content."""
        # Apply all language-specific cleanings
        text = self._preprocess_arabic(text)
        text = self._preprocess_french(text)
        text = self._preprocess_english(text)
        return text
    
    def _general_cleaning(self, text: str) -> str:
        """General text cleaning applicable to all languages."""
        
        # Remove URLs
        if self.do_remove_urls:
            url_count = len(self.URL_PATTERN.findall(text))
            text = self.URL_PATTERN.sub(' ', text)
            self._last_stats.urls_removed = url_count
        
        # Remove email addresses
        if self.do_remove_emails:
            text = self.EMAIL_PATTERN.sub(' ', text)
        
        # Remove excessive punctuation (keep single instances)
        text = re.sub(r'([!?.]){3,}', r'\1', text)
        
        # Remove control characters (except newlines and tabs)
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)
        
        # Remove zero-width characters
        text = re.sub(r'[\u200b-\u200f\u2028-\u202f\u2060-\u206f\ufeff]', '', text)
        
        # Remove standalone special characters
        text = re.sub(r'^[\^#\*\-=]+$', '', text, flags=re.MULTILINE)
        
        return text
    
    def _filter_low_quality_lines(self, text: str) -> str:
        """Filter out lines that are likely metadata or noise."""
        lines = text.split('\n')
        filtered_lines = []
        removed_count = 0
        
        for line in lines:
            stripped = line.strip()
            
            # Skip empty lines (but keep them for structure)
            if not stripped:
                filtered_lines.append('')
                continue
            
            # Skip very short lines that don't form sentences
            if len(stripped) < self.min_line_length:
                removed_count += 1
                continue
            
            # Skip lines with too few words (likely metadata)
            word_count = len(stripped.split())
            if word_count < self.min_word_count:
                # Exception: Keep if it looks like a date or heading
                if not self._is_valid_short_line(stripped):
                    removed_count += 1
                    continue
            
            # Skip lines that are just dates
            if self.JUST_DATA_PATTERN.match(stripped):
                removed_count += 1
                continue
            
            # Skip Wikipedia section footers
            if self._is_wiki_footer(stripped):
                removed_count += 1
                continue
            
            filtered_lines.append(line)
        
        self._last_stats.lines_removed = removed_count
        return '\n'.join(filtered_lines)
    
    def _is_valid_short_line(self, line: str) -> bool:
        """Check if a short line should be kept (heading, date, etc.)."""
        # Keep lines ending with punctuation (likely complete sentences)
        if line.endswith(('.', ':', '؟', '?', '!')):
            return True
        
        # Keep lines that look like headings (capitalized or Arabic)
        if line[0].isupper() or '\u0600' <= line[0] <= '\u06FF':
            return True
        
        # Keep numbered items
        if re.match(r'^\d+[\.\)]\s*\w', line):
            return True
        
        return False
    
    def _is_wiki_footer(self, line: str) -> bool:
        """Check if line is a Wikipedia footer element."""
        footer_patterns = [
            r'^[\^↑]',  # Reference markers
            r'^\d+\.\s*$',  # Just a number with period
            r'^ا\s*ب\s*ج$',  # Arabic letter lists
            r'^a\s*b\s*c$',  # Letter lists
        ]
        for pattern in footer_patterns:
            if re.match(pattern, line, re.IGNORECASE):
                return True
        return False
    
    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace while preserving paragraph structure."""
        
        # Split into lines
        lines = text.split('\n')
        
        # Clean each line
        cleaned_lines = []
        prev_empty = False
        
        for line in lines:
            # Collapse multiple spaces to single space
            line = re.sub(r'[ \t]+', ' ', line).strip()
            
            # Track consecutive empty lines
            if not line:
                if not prev_empty:
                    cleaned_lines.append('')
                prev_empty = True
            else:
                cleaned_lines.append(line)
                prev_empty = False
        
        # Join and collapse multiple newlines to max 2 (paragraph break)
        text = '\n'.join(cleaned_lines)
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        return text
    
    # =========================================================================
    # PUBLIC UTILITY METHODS
    # =========================================================================
    
    def remove_arabic_diacritics(self, text: str) -> str:
        """Remove Arabic diacritics (tashkeel) from text."""
        return self.ARABIC_DIACRITICS.sub('', text)
    
    def get_stats(self) -> PreprocessingStats:
        """Get statistics from the last preprocessing operation."""
        return self._last_stats
    
    def extract_clean_sentences(self, text: str, min_length: int = 20) -> List[str]:
        """
        Extract clean sentences from text.
        
        Args:
            text: Preprocessed text
            min_length: Minimum sentence length to include
            
        Returns:
            List of clean sentences
        """
        # Split on sentence boundaries
        sentence_pattern = re.compile(r'[.!?؟。]\s+')
        sentences = sentence_pattern.split(text)
        
        clean_sentences = []
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) >= min_length:
                clean_sentences.append(sentence)
        
        return clean_sentences
    
    def extract_metadata_from_text(self, text: str) -> Dict[str, Any]:
        """
        Extract structured metadata from text (dates, names, etc.).
        
        Args:
            text: Raw text
            
        Returns:
            Dictionary of extracted metadata
        """
        metadata = {}
        
        # Extract dates (various formats)
        date_patterns = [
            r'\d{1,2}\s+(?:يناير|فبراير|مارس|أبريل|مايو|يونيو|يوليو|أغسطس|سبتمبر|أكتوبر|نوفمبر|ديسمبر)\s+\d{4}',
            r'\d{1,2}\s+(?:janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)\s+\d{4}',
            r'\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}',
            r'\d{4}-\d{2}-\d{2}',
            r'\d{1,2}/\d{1,2}/\d{4}',
        ]
        
        dates_found = []
        for pattern in date_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            dates_found.extend(matches)
        
        if dates_found:
            metadata['dates_mentioned'] = list(set(dates_found))[:10]
        
        # Extract key figures (names that appear multiple times)
        # Tunisian Revolution specific names
        key_names = [
            'محمد البوعزيزي', 'Mohamed Bouazizi', 'Bouazizi',
            'بن علي', 'Ben Ali', 'زين العابدين',
            'سيدي بوزيد', 'Sidi Bouzid',
            'الغنوشي', 'Ghannouchi', 'المبزع', 'Mebazaa',
            'فادية حمدي', 'Fadia Hamdi'
        ]
        
        mentioned_names = []
        text_lower = text.lower()
        for name in key_names:
            if name.lower() in text_lower:
                mentioned_names.append(name)
        
        if mentioned_names:
            metadata['key_figures'] = list(set(mentioned_names))
        
        # Extract years mentioned
        years = re.findall(r'\b(20[01]\d|19[89]\d)\b', text)
        if years:
            metadata['years_mentioned'] = list(set(years))
        
        return metadata


class DataCleaner:
    """
    Comprehensive data cleaning utilities for the RAG pipeline.
    Handles deduplication and quality filtering.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.preprocessor = TextPreprocessor(config)
        
        # Quality thresholds
        self.min_content_length = self.config.get('min_content_length', 100)
        self.max_duplicate_ratio = self.config.get('max_duplicate_ratio', 0.8)
    
    def clean_document(self, content: str, language: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
        """
        Clean a document and extract quality metadata.
        
        Args:
            content: Raw document content
            language: Document language
            
        Returns:
            Tuple of (cleaned_content, quality_metadata)
        """
        # Preprocess
        cleaned = self.preprocessor.preprocess(content, language)
        
        # Get preprocessing stats
        stats = self.preprocessor.get_stats()
        
        # Extract metadata
        metadata = self.preprocessor.extract_metadata_from_text(cleaned)
        
        # Add quality metrics
        metadata['preprocessing'] = {
            'original_length': stats.original_length,
            'final_length': stats.final_length,
            'compression_ratio': stats.compression_ratio,
            'lines_removed': stats.lines_removed,
        }
        
        # Calculate content quality score
        metadata['quality_score'] = self._calculate_quality_score(cleaned, stats)
        
        return cleaned, metadata
    
    def _calculate_quality_score(self, text: str, stats: PreprocessingStats) -> float:
        """
        Calculate a quality score for the cleaned text.
        
        Args:
            text: Cleaned text
            stats: Preprocessing statistics
            
        Returns:
            Quality score between 0 and 1
        """
        score = 1.0
        
        # Penalize very short content
        if len(text) < self.min_content_length:
            score *= 0.5
        elif len(text) < self.min_content_length * 2:
            score *= 0.8
        
        # Penalize excessive compression (likely noisy source)
        if stats.compression_ratio > 0.7:
            score *= 0.7
        elif stats.compression_ratio > 0.5:
            score *= 0.9
        
        # Reward content with good sentence structure
        sentences = text.split('.')
        avg_sentence_length = sum(len(s) for s in sentences) / max(len(sentences), 1)
        if 50 <= avg_sentence_length <= 200:
            score *= 1.1  # Bonus for good sentence length
        
        return min(score, 1.0)
    
    def deduplicate_texts(self, texts: List[str], threshold: float = 0.8) -> List[int]:
        """
        Find duplicate texts using simple similarity.
        
        Args:
            texts: List of texts to check
            threshold: Similarity threshold for duplicates
            
        Returns:
            Indices of unique texts
        """
        unique_indices = []
        seen_hashes = set()
        
        for i, text in enumerate(texts):
            # Create a simple hash from first/last 100 chars
            text_sig = text[:100] + text[-100:] if len(text) > 200 else text
            text_hash = hash(text_sig.lower().strip())
            
            if text_hash not in seen_hashes:
                seen_hashes.add(text_hash)
                unique_indices.append(i)
        
        return unique_indices


# Module-level convenience functions
def preprocess_text(text: str, language: Optional[str] = None, config: Optional[Dict] = None) -> str:
    """Convenience function to preprocess text."""
    preprocessor = TextPreprocessor(config)
    return preprocessor.preprocess(text, language)


def clean_arabic_text(text: str) -> str:
    """Clean Arabic text with default settings."""
    preprocessor = TextPreprocessor()
    return preprocessor.preprocess(text, language='ar')


def clean_french_text(text: str) -> str:
    """Clean French text with default settings."""
    preprocessor = TextPreprocessor()
    return preprocessor.preprocess(text, language='fr')


def clean_english_text(text: str) -> str:
    """Clean English text with default settings."""
    preprocessor = TextPreprocessor()
    return preprocessor.preprocess(text, language='en')


def preprocess_document(
    content: str,
    language: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None
) -> Tuple[str, Dict[str, Any]]:
    """
    Convenience function to preprocess a document.
    
    Args:
        content: Raw document content
        language: Language code
        config: Preprocessing configuration
        
    Returns:
        Tuple of (preprocessed_text, extracted_metadata)
    """
    cleaner = DataCleaner(config)
    return cleaner.clean_document(content, language)
