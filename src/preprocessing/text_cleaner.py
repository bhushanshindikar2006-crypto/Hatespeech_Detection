"""
Text cleaning utilities with emoji handling
"""

import html
import re
import unicodedata
from typing import List, Tuple
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from .emoji_handler import EmojiHandler


def ensure_nltk_resources(resources: Tuple[Tuple[str, str], ...] = (
    ('tokenizers/punkt', 'punkt'),
    ('tokenizers/punkt_tab', 'punkt_tab'),
    ('corpora/stopwords', 'stopwords'),
    ('corpora/wordnet', 'wordnet'),
)) -> None:
    """Ensure required NLTK datasets exist without noisy repeated downloads."""
    for resource_path, package_name in resources:
        try:
            nltk.data.find(resource_path)
        except (LookupError, OSError):
            try:
                nltk.download(package_name, quiet=True)
            except Exception:
                # Some environments may lack punkt_tab on older NLTK versions or run offline.
                pass


class TextCleaner:
    """Main text cleaning class"""

    def __init__(self, language: str = 'english'):
        self.language = language
        ensure_nltk_resources()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words(language))
        self.emoji_handler = EmojiHandler()

        self.url_pattern = re.compile(r'http\S+|www\S+|https\S+')
        self.mention_pattern = re.compile(r'@\w+')
        self.hashtag_pattern = re.compile(r'#(\w+)')
        self.special_chars_pattern = re.compile(r'[^a-zA-Z\s]')
        self.multiple_spaces_pattern = re.compile(r'\s+')

    def clean_text(self,
                   text: str,
                   remove_urls: bool = True,
                   remove_mentions: bool = True,
                   remove_hashtags: bool = True,
                   remove_special_chars: bool = True,
                   lowercase: bool = True,
                   convert_emojis: bool = True,
                   remove_emojis: bool = False,
                   remove_extra_spaces: bool = True) -> str:
        """Clean text with configurable normalization steps."""
        if not isinstance(text, str):
            text = '' if text is None else str(text)

        # Decode HTML entities (e.g. &amp;, &#128514;) before emoji/regex cleaning.
        text = html.unescape(text)

        if remove_urls:
            text = self.url_pattern.sub(' ', text)

        if remove_mentions:
            text = self.mention_pattern.sub(' ', text)

        if remove_hashtags:
            text = self.hashtag_pattern.sub(r'\1', text)

        if convert_emojis and not remove_emojis:
            text = self.emoji_handler.convert_emojis(text)
        elif remove_emojis:
            text = self.emoji_handler.remove_emojis(text)

        # Normalize accented characters before stripping non-ASCII symbols.
        text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('utf-8')

        if remove_special_chars:
            text = self.special_chars_pattern.sub(' ', text)

        if lowercase:
            text = text.lower()

        if remove_extra_spaces:
            text = self.multiple_spaces_pattern.sub(' ', text).strip()

        return text

    def preprocess_for_model(self,
                             text: str,
                             remove_stopwords: bool = False,
                             lemmatize: bool = True) -> str:
        """Preprocess text specifically for model input."""
        text = self.clean_text(text, convert_emojis=True)
        tokens = nltk.word_tokenize(text)

        if remove_stopwords:
            tokens = [t for t in tokens if t not in self.stop_words]

        if lemmatize:
            tokens = [self.lemmatizer.lemmatize(t) for t in tokens]

        return ' '.join(tokens)

    def extract_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        if not isinstance(text, str):
            text = '' if text is None else str(text)
        return nltk.sent_tokenize(text)

    def detect_hate_emojis(self, text: str) -> List[str]:
        """Detect hate emojis in text."""
        return self.emoji_handler.detect_hate_emojis(text)
