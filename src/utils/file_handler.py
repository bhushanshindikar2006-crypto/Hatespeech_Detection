"""
File handling utilities for different input formats
"""

import json
from pathlib import Path
from typing import Optional, Union
import PyPDF2
import docx

try:
    import chardet
except ImportError:
    chardet = None


class FileHandler:
    """Handle different file formats."""

    SUPPORTED_EXTENSIONS = {'.txt', '.pdf', '.docx', '.csv', '.json'}

    @classmethod
    def read_file(cls, file_path: Union[str, Path]) -> Optional[str]:
        """Read text from various file formats."""
        file_path = Path(file_path)

        if not file_path.exists():
            return None

        ext = file_path.suffix.lower()
        readers = {
            '.txt': cls._read_txt,
            '.pdf': cls._read_pdf,
            '.docx': cls._read_docx,
            '.csv': cls._read_csv,
            '.json': cls._read_json,
        }
        reader = readers.get(ext)
        if reader is None:
            return None
        return reader(file_path)

    @classmethod
    def _read_txt(cls, file_path: Path) -> str:
        """Read text file with encoding detection and safe fallback."""
        with open(file_path, 'rb') as f:
            raw = f.read()

        encoding = 'utf-8'
        if chardet is not None and raw:
            detected = chardet.detect(raw)
            if detected and detected.get('encoding'):
                encoding = detected['encoding']

        try:
            return raw.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            return raw.decode('utf-8', errors='replace')

    @classmethod
    def _read_pdf(cls, file_path: Path) -> str:
        """Read PDF file."""
        text = []
        try:
            with open(file_path, 'rb') as f:
                pdf_reader = PyPDF2.PdfReader(f)
                for page in pdf_reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text.append(page_text)
        except Exception:
            return ""

        return '\n'.join(text)

    @classmethod
    def _read_docx(cls, file_path: Path) -> str:
        """Read Word document."""
        text = []
        try:
            doc = docx.Document(file_path)
            for paragraph in doc.paragraphs:
                if paragraph.text:
                    text.append(paragraph.text)
        except Exception:
            return ""

        return '\n'.join(text)

    @classmethod
    def _read_csv(cls, file_path: Path) -> str:
        """Read CSV file as text."""
        import pandas as pd
        try:
            df = pd.read_csv(file_path)
            return df.to_string()
        except Exception:
            return ""

    @classmethod
    def _read_json(cls, file_path: Path) -> str:
        """Read JSON file as formatted text."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return json.dumps(data, indent=2)
        except Exception:
            return ""

    @classmethod
    def save_text(cls, text: str, file_path: Union[str, Path]) -> bool:
        """Save text to file."""
        file_path = Path(file_path)
        try:
            file_path.parent.mkdir(parents=True, exist_ok=True)
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(text)
            return True
        except Exception:
            return False

    @classmethod
    def get_file_info(cls, file_path: Union[str, Path]) -> dict:
        """Get file information."""
        file_path = Path(file_path)
        if not file_path.exists():
            return {}

        stats = file_path.stat()
        return {
            'name': file_path.name,
            'size': stats.st_size,
            'size_mb': stats.st_size / (1024 * 1024),
            'modified': stats.st_mtime,
            'extension': file_path.suffix,
            'directory': str(file_path.parent),
        }
