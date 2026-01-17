"""
=============================================================================
Tunisian Heritage RAG System - Logging Utilities
=============================================================================
Centralized logging configuration for all modules.
"""

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional
import sys

# Rich console for pretty output (optional)
try:
    from rich.console import Console
    from rich.logging import RichHandler
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False


class RAGLogger:
    """
    Centralized logger for the RAG system.
    Provides both file and console logging with optional rich formatting.
    """
    
    _instance: Optional['RAGLogger'] = None
    _initialized: bool = False
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(
        self,
        name: str = "tunisian_rag",
        level: str = "INFO",
        log_file: Optional[str] = None,
        use_rich: bool = True
    ):
        if RAGLogger._initialized:
            return
            
        self.name = name
        self.level = getattr(logging, level.upper(), logging.INFO)
        self.log_file = log_file
        self.use_rich = use_rich and RICH_AVAILABLE
        
        # Create logger
        self.logger = logging.getLogger(name)
        self.logger.setLevel(self.level)
        self.logger.handlers = []  # Clear existing handlers
        
        # Console handler
        if self.use_rich:
            console_handler = RichHandler(
                rich_tracebacks=True,
                markup=True,
                show_path=False
            )
        else:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            ))
        
        console_handler.setLevel(self.level)
        self.logger.addHandler(console_handler)
        
        # File handler (if specified)
        if log_file:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            
            file_handler = logging.FileHandler(log_file, encoding='utf-8')
            file_handler.setLevel(self.level)
            file_handler.setFormatter(logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            ))
            self.logger.addHandler(file_handler)
        
        RAGLogger._initialized = True
    
    def get_logger(self, module_name: Optional[str] = None) -> logging.Logger:
        """Get a logger instance for a specific module."""
        if module_name:
            return logging.getLogger(f"{self.name}.{module_name}")
        return self.logger
    
    @classmethod
    def reset(cls):
        """Reset the singleton instance (useful for testing)."""
        cls._instance = None
        cls._initialized = False


def get_logger(module_name: Optional[str] = None) -> logging.Logger:
    """
    Convenience function to get a logger instance.
    
    Args:
        module_name: Optional module name for hierarchical logging
        
    Returns:
        Logger instance
    """
    rag_logger = RAGLogger()
    return rag_logger.get_logger(module_name)


def setup_logging(config: dict) -> logging.Logger:
    """
    Setup logging from configuration dictionary.
    
    Args:
        config: Configuration dictionary with logging settings
        
    Returns:
        Configured logger instance
    """
    log_config = config.get('logging', {})
    
    rag_logger = RAGLogger(
        name="tunisian_rag",
        level=log_config.get('level', 'INFO'),
        log_file=log_config.get('file'),
        use_rich=True
    )
    
    return rag_logger.get_logger()


class Timer:
    """Context manager for timing operations."""
    
    def __init__(self, name: str, logger: Optional[logging.Logger] = None):
        self.name = name
        self.logger = logger or get_logger()
        self.start_time = None
        self.end_time = None
    
    def __enter__(self):
        self.start_time = datetime.now()
        self.logger.debug(f"Starting: {self.name}")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = datetime.now()
        duration = (self.end_time - self.start_time).total_seconds()
        self.logger.info(f"Completed: {self.name} in {duration:.2f}s")
        return False
    
    @property
    def duration(self) -> float:
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return 0.0


if __name__ == "__main__":
    # Test logging
    logger = get_logger("test")
    logger.info("This is an info message")
    logger.warning("This is a warning")
    logger.error("This is an error")
    
    with Timer("test operation", logger):
        import time
        time.sleep(1)
