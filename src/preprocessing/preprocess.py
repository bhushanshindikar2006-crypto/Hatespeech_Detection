"""
Basic preprocessing module
"""

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from typing import List, Optional, Dict
from .text_cleaner import TextCleaner, ensure_nltk_resources
from .emoji_handler import EmojiHandler


class Preprocessor:
    """Main text preprocessor class"""

    def __init__(self,
                 remove_stopwords: bool = False,
                 lemmatize: bool = True,
                 max_length: Optional[int] = None):
        ensure_nltk_resources()
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.max_length = max_length
        self.cleaner = TextCleaner()
        self.emoji_handler = EmojiHandler()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))

    def preprocess(self,
                   text: str,
                   remove_stopwords: Optional[bool] = None,
                   lemmatize: Optional[bool] = None) -> str:
        """Preprocess a single text string."""
        if not isinstance(text, str):
            text = '' if text is None else str(text)

        use_stopwords = self.remove_stopwords if remove_stopwords is None else remove_stopwords
        use_lemmatize = self.lemmatize if lemmatize is None else lemmatize

        # clean_text already converts emojis and normalizes text.
        cleaned = self.cleaner.clean_text(text, convert_emojis=True)
        tokens = nltk.word_tokenize(cleaned.lower())

        if use_stopwords:
            tokens = [t for t in tokens if t not in self.stop_words]

        if use_lemmatize:
            tokens = [self.lemmatizer.lemmatize(t) for t in tokens]

        if self.max_length and len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]

        return ' '.join(tokens)

    def preprocess_batch(self,
                         texts: List[str],
                         remove_stopwords: Optional[bool] = None,
                         lemmatize: Optional[bool] = None) -> List[str]:
        """Preprocess a batch of texts."""
        return [
            self.preprocess(text, remove_stopwords=remove_stopwords, lemmatize=lemmatize)
            for text in texts
        ]

    def fit_transform(self, texts: List[str]) -> List[str]:
        """Fit and transform (for scikit-learn compatibility)."""
        return self.preprocess_batch(texts)

    def transform(self, texts: List[str]) -> List[str]:
        """Transform texts (for scikit-learn compatibility)."""
        return self.preprocess_batch(texts)

    def get_statistics(self, text: str) -> Dict:
        """Get text statistics."""
        if not isinstance(text, str):
            text = '' if text is None else str(text)
        sentences = nltk.sent_tokenize(text)
        words = text.split()
        hate_emojis = self.emoji_handler.detect_hate_emojis(text)

        return {
            'char_count': len(text),
            'word_count': len(words),
            'sentence_count': len(sentences),
            'avg_word_length': sum(len(w) for w in words) / max(len(words), 1),
            'has_emoji': len(hate_emojis) > 0,
            'hate_emojis': hate_emojis,
        }


# Alias for backward compatibility
BasePreprocessor = Preprocessor
