"""
Advanced logging utility for the project
"""

from datetime import datetime, timezone
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys
import traceback


class ColoredFormatter(logging.Formatter):
    """Console formatter that applies ANSI colors without mutating LogRecord."""

    COLORS = {
        'DEBUG': '\033[36m',
        'INFO': '\033[32m',
        'WARNING': '\033[33m',
        'ERROR': '\033[31m',
        'CRITICAL': '\033[35m',
        'RESET': '\033[0m',
    }

    def format(self, record: logging.LogRecord) -> str:
        original_levelname = record.levelname
        try:
            if original_levelname in self.COLORS:
                record.levelname = (
                    f"{self.COLORS[original_levelname]}{original_levelname}{self.COLORS['RESET']}"
                )
            return super().format(record)
        finally:
            record.levelname = original_levelname


class JsonFormatter(logging.Formatter):
    """Structured JSON formatter."""

    def format(self, record: logging.LogRecord) -> str:
        log_record = {
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'name': record.name,
            'level': record.levelname,
            'module': record.module,
            'line': record.lineno,
            'message': record.getMessage(),
        }

        context = getattr(record, 'context', None)
        if context:
            log_record['context'] = context

        if record.exc_info:
            log_record['exception'] = {
                'type': str(record.exc_info[0].__name__),
                'message': str(record.exc_info[1]),
                'traceback': traceback.format_exception(*record.exc_info),
            }

        return json.dumps(log_record)


class AdvancedLogger:
    """
    Advanced logging with multiple outputs and formats
    """

    def __init__(self, name: str = 'hatespeech', log_dir: str = 'logs'):
        self.name = name
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.DEBUG)
        self.logger.propagate = False
        self.logger.handlers.clear()

        self._add_console_handler()
        self._add_file_handler()
        self._add_json_handler()
        self._add_error_handler()

    def _add_console_handler(self) -> None:
        """Add console handler with colored output."""
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        formatter = ColoredFormatter(
            '%(asctime)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
        )
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)

    def _add_file_handler(self) -> None:
        """Add rotating file handler."""
        log_file = self.log_dir / f'{self.name}.log'
        file_handler = RotatingFileHandler(
            log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding='utf-8'
        )
        file_handler.setLevel(logging.DEBUG)
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
        )
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)

    def _add_json_handler(self) -> None:
        """Add JSON log handler for structured logging."""
        json_file = self.log_dir / f'{self.name}_json.log'
        json_handler = RotatingFileHandler(
            json_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding='utf-8'
        )
        json_handler.setLevel(logging.DEBUG)
        json_handler.setFormatter(JsonFormatter())
        self.logger.addHandler(json_handler)

    def _add_error_handler(self) -> None:
        """Add separate handler for errors only."""
        error_file = self.log_dir / f'{self.name}_error.log'
        error_handler = RotatingFileHandler(
            error_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding='utf-8'
        )
        error_handler.setLevel(logging.ERROR)
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
        )
        error_handler.setFormatter(formatter)
        self.logger.addHandler(error_handler)

    def get_logger(self) -> logging.Logger:
        """Return the configured logger."""
        return self.logger

    def log_with_context(self, level: str, message: str, **context) -> None:
        """Log with additional structured context in a thread-safe way."""
        numeric_level = getattr(logging, level.upper(), logging.INFO)
        self.logger.log(numeric_level, message, extra={'context': context})


# Create default logger instance
default_logger = AdvancedLogger().get_logger()
