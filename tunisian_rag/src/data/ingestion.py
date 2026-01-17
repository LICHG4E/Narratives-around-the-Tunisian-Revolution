"""
Data ingestion module - loads documents from various file formats.
Supports: txt, json, csv, pdf, html
"""

import os
import json
import csv
import re
from pathlib import Path
from typing import Dict, List, Optional, Any, Generator, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import traceback

# Encoding detection
try:
    import chardet
    CHARDET_AVAILABLE = True
except ImportError:
    CHARDET_AVAILABLE = False

# Language detection
try:
    from langdetect import detect, LangDetectException
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False
    LangDetectException = Exception  # Fallback

# PDF handling
try:
    from pypdf import PdfReader
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

# HTML parsing
from bs4 import BeautifulSoup

# Local imports
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.utils.logger import get_logger

logger = get_logger("ingestion")


@dataclass
class Document:
    """
    Represents a loaded document with metadata.
    """
    doc_id: str                          # Unique document identifier
    content: str                          # Raw text content
    source_path: str                      # Original file path
    file_type: str                        # File extension/type
    language: Optional[str] = None        # Detected language (ar, fr, en)
    title: Optional[str] = None           # Document title if available
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def __post_init__(self):
        # Generate doc_id if not provided
        if not self.doc_id:
            self.doc_id = self._generate_id()
    
    def _generate_id(self) -> str:
        """Generate a unique ID based on content hash."""
        content_hash = hashlib.md5(self.content.encode('utf-8')).hexdigest()[:12]
        filename = Path(self.source_path).stem
        return f"{filename}_{content_hash}"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert document to dictionary."""
        return {
            'doc_id': self.doc_id,
            'content': self.content,
            'source_path': self.source_path,
            'file_type': self.file_type,
            'language': self.language,
            'title': self.title,
            'metadata': self.metadata,
            'created_at': self.created_at,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Document':
        """Create document from dictionary."""
        return cls(**data)


class DocumentLoader:
    """
    Loads documents from various file formats.
    Handles encoding detection and basic cleaning.
    """
    
    SUPPORTED_EXTENSIONS = {'.txt', '.json', '.csv', '.pdf', '.html', '.htm'}
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.supported_languages = self.config.get('languages', {}).get('supported', ['ar', 'fr', 'en'])
        self._stats = {
            'loaded': 0,
            'failed': 0,
            'skipped': 0,
        }
    
    def load_directory(
        self, 
        directory: str,
        recursive: bool = True,
        file_types: Optional[List[str]] = None
    ) -> Generator[Document, None, None]:
        """
        Load all documents from a directory.
        
        Args:
            directory: Path to directory containing documents
            recursive: Whether to search subdirectories
            file_types: List of file extensions to load (e.g., ['.txt', '.pdf'])
            
        Yields:
            Document objects
        """
        directory = Path(directory)
        
        if not directory.exists():
            logger.error(f"Directory not found: {directory}")
            return
        
        # Determine which file types to load
        extensions = set(file_types) if file_types else self.SUPPORTED_EXTENSIONS
        
        # Find all matching files
        pattern = '**/*' if recursive else '*'
        
        for file_path in directory.glob(pattern):
            if file_path.is_file() and file_path.suffix.lower() in extensions:
                try:
                    doc = self.load_file(str(file_path))
                    if doc:
                        self._stats['loaded'] += 1
                        yield doc
                except Exception as e:
                    logger.error(f"Failed to load {file_path}: {e}")
                    self._stats['failed'] += 1
    
    def load_file(self, file_path: str) -> Optional[Document]:
        """
        Load a single file and return a Document object.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Document object or None if loading failed
        """
        file_path = Path(file_path)
        extension = file_path.suffix.lower()
        
        logger.debug(f"Loading file: {file_path}")
        
        # Route to appropriate loader based on file type
        loaders = {
            '.txt': self._load_text,
            '.json': self._load_json,
            '.csv': self._load_csv,
            '.pdf': self._load_pdf,
            '.html': self._load_html,
            '.htm': self._load_html,
        }
        
        loader = loaders.get(extension)
        if not loader:
            logger.warning(f"Unsupported file type: {extension}")
            return None
        
        content, metadata = loader(file_path)
        
        if not content or len(content.strip()) < 10:
            logger.warning(f"Empty or too short content in {file_path}")
            return None
        
        # Detect language
        language = self._detect_language(content)
        
        # Extract title from filename or content
        title = self._extract_title(file_path, content)
        
        return Document(
            doc_id="",  # Will be auto-generated
            content=content,
            source_path=str(file_path),
            file_type=extension,
            language=language,
            title=title,
            metadata=metadata,
        )
    
    def _load_text(self, file_path: Path) -> Tuple[str, Dict]:
        """Load plain text file with encoding detection."""
        try:
            with open(file_path, 'rb') as f:
                raw_data = f.read()
        except IOError as e:
            logger.error(f"Cannot read file {file_path}: {e}")
            return "", {'error': str(e)}
        
        # Try multiple encoding detection strategies
        encoding = 'utf-8'
        confidence = 0.0
        
        if CHARDET_AVAILABLE:
            try:
                detected = chardet.detect(raw_data)
                encoding = detected.get('encoding', 'utf-8') or 'utf-8'
                confidence = detected.get('confidence', 0)
            except Exception as e:
                logger.warning(f"Encoding detection failed for {file_path}: {e}")
        
        # Try decoding with various encodings
        content = None
        encodings_to_try = [encoding, 'utf-8', 'utf-8-sig', 'cp1256', 'iso-8859-1', 'latin-1']
        used_encoding = None
        
        for enc in encodings_to_try:
            try:
                content = raw_data.decode(enc)
                used_encoding = enc
                break
            except (UnicodeDecodeError, LookupError):
                continue
        
        if content is None:
            # Last resort: decode with errors replaced
            content = raw_data.decode('utf-8', errors='replace')
            used_encoding = 'utf-8 (with replacements)'
            logger.warning(f"Used fallback decoding for {file_path}")
        
        metadata = {
            'encoding': used_encoding,
            'encoding_confidence': confidence,
            'file_size': len(raw_data),
        }
        
        return content, metadata
    
    def _load_json(self, file_path: Path) -> Tuple[str, Dict]:
        """Load JSON file and extract text content."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in {file_path}: {e}")
            return "", {'error': f'JSON parse error: {e}'}
        except IOError as e:
            logger.error(f"Cannot read file {file_path}: {e}")
            return "", {'error': str(e)}
        
        # Handle different JSON structures
        try:
            if isinstance(data, str):
                content = data
            elif isinstance(data, dict):
                # Try common content fields
                content = data.get('content') or data.get('text') or data.get('body') or ''
                if not content:
                    # Concatenate all string values
                    content = '\n'.join(
                        str(v) for v in data.values() 
                        if isinstance(v, (str, int, float))
                    )
            elif isinstance(data, list):
                # Concatenate all items
                content = '\n'.join(
                    item.get('content', str(item)) if isinstance(item, dict) else str(item)
                    for item in data
                )
            else:
                content = str(data)
        except Exception as e:
            logger.error(f"Error processing JSON structure in {file_path}: {e}")
            content = str(data)
        
        metadata = {'json_structure': type(data).__name__}
        
        return content, metadata
    
    def _load_csv(self, file_path: Path) -> Tuple[str, Dict]:
        """Load CSV file and convert to text."""
        content_parts = []
        headers = []
        
        try:
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                # Try to detect dialect
                sample = f.read(4096)
                f.seek(0)
                
                try:
                    dialect = csv.Sniffer().sniff(sample)
                except csv.Error:
                    dialect = csv.excel
                
                reader = csv.DictReader(f, dialect=dialect)
                headers = reader.fieldnames or []
                
                for row in reader:
                    # Convert each row to readable text
                    row_text = ' | '.join(f"{k}: {v}" for k, v in row.items() if v)
                    if row_text.strip():
                        content_parts.append(row_text)
        except Exception as e:
            logger.error(f"Error reading CSV {file_path}: {e}")
            return "", {'error': str(e)}
        
        content = '\n'.join(content_parts)
        metadata = {
            'csv_headers': headers,
            'row_count': len(content_parts),
        }
        
        return content, metadata
    
    def _load_pdf(self, file_path: Path) -> tuple[str, Dict]:
        """Load PDF file and extract text."""
        if not PDF_AVAILABLE:
            logger.warning("pypdf not installed, cannot load PDF files")
            return "", {}
        
        content_parts = []
        
        try:
            reader = PdfReader(str(file_path))
            
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text()
                if text:
                    content_parts.append(f"[Page {page_num + 1}]\n{text}")
            
            metadata = {
                'page_count': len(reader.pages),
                'pdf_info': dict(reader.metadata) if reader.metadata else {},
            }
            
        except Exception as e:
            logger.error(f"Error reading PDF {file_path}: {e}")
            return "", {}
        
        return '\n\n'.join(content_parts), metadata
    
    def _load_html(self, file_path: Path) -> Tuple[str, Dict]:
        """Load HTML file and extract text content."""
        try:
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                html_content = f.read()
        except IOError as e:
            logger.error(f"Cannot read file {file_path}: {e}")
            return "", {'error': str(e)}
        
        # Try different parsers
        parsers = ['lxml', 'html.parser', 'html5lib']
        soup = None
        
        for parser in parsers:
            try:
                soup = BeautifulSoup(html_content, parser)
                break
            except Exception:
                continue
        
        if soup is None:
            logger.error(f"Could not parse HTML in {file_path}")
            return html_content, {'error': 'HTML parsing failed'}
        
        # Remove script and style elements
        for element in soup(['script', 'style', 'nav', 'footer', 'header', 'aside', 'noscript']):
            element.decompose()
        
        # Extract text
        content = soup.get_text(separator='\n', strip=True)
        
        # Extract metadata
        title = soup.find('title')
        meta_desc = soup.find('meta', attrs={'name': 'description'})
        
        metadata = {
            'html_title': title.string if title else None,
            'meta_description': meta_desc.get('content') if meta_desc else None,
        }
        
        return content, metadata
    
    def _detect_language(self, content: str) -> Optional[str]:
        """Detect the primary language of the content."""
        if not LANGDETECT_AVAILABLE:
            # Fallback: detect Arabic by character presence
            arabic_chars = sum(1 for c in content if '\u0600' <= c <= '\u06FF')
            if arabic_chars > len(content) * 0.1:
                return 'ar'
            return 'en'  # Default to English
        
        try:
            # Use a clean sample of the content for efficiency
            sample = content[:2000] if len(content) > 2000 else content
            
            # Remove URLs and numbers which confuse language detection
            sample = re.sub(r'https?://\S+', '', sample)
            sample = re.sub(r'\d+', '', sample)
            
            if not sample.strip():
                return None
            
            detected = detect(sample)
            
            # Map to our supported languages
            language_map = {
                'ar': 'ar',
                'fr': 'fr', 
                'en': 'en',
                'arabic': 'ar',
                'french': 'fr',
                'english': 'en',
            }
            
            return language_map.get(detected, detected)
            
        except LangDetectException:
            return None
        except Exception as e:
            logger.warning(f"Language detection error: {e}")
            return None
    
    def _extract_title(self, file_path: Path, content: str) -> str:
        """Extract a title from the filename or content."""
        # Clean up filename as title
        filename = file_path.stem
        
        # Remove common prefixes/patterns
        title = re.sub(r'^(wiki_|news_|guardian_|bbc_|aljazeera_)', '', filename)
        title = re.sub(r'[_-]+', ' ', title)
        title = title.strip().title()
        
        # URL decode if needed
        try:
            from urllib.parse import unquote
            title = unquote(title)
        except:
            pass
        
        return title if title else filename
    
    def get_stats(self) -> Dict[str, int]:
        """Return loading statistics."""
        return self._stats.copy()
    
    def reset_stats(self):
        """Reset statistics counters."""
        self._stats = {'loaded': 0, 'failed': 0, 'skipped': 0}


def load_all_documents(
    data_path: str,
    config: Optional[Dict[str, Any]] = None
) -> List[Document]:
    """
    Convenience function to load all documents from a directory.
    
    Args:
        data_path: Path to data directory
        config: Optional configuration dictionary
        
    Returns:
        List of Document objects
    """
    loader = DocumentLoader(config)
    documents = list(loader.load_directory(data_path))
    
    stats = loader.get_stats()
    logger.info(f"Loaded {stats['loaded']} documents, {stats['failed']} failed")
    
    return documents


if __name__ == "__main__":
    # Test loading
    import sys
    
    data_path = sys.argv[1] if len(sys.argv) > 1 else "../../../revolution_data"
    
    loader = DocumentLoader()
    
    for doc in loader.load_directory(data_path):
        print(f"\n{'='*60}")
        print(f"Title: {doc.title}")
        print(f"Language: {doc.language}")
        print(f"Type: {doc.file_type}")
        print(f"Content preview: {doc.content[:200]}...")
        print(f"Metadata: {doc.metadata}")
