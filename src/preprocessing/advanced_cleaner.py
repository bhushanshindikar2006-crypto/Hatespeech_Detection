"""
Advanced text preprocessing with multiple cleaning strategies
"""

import html
import random
import re
import unicodedata
from typing import List, Tuple, Dict, Optional
import emoji
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.tokenize import word_tokenize, sent_tokenize
from .emoji_handler import EmojiHandler
from .text_cleaner import ensure_nltk_resources

try:
    import spacy
except ImportError:
    spacy = None


class AdvancedTextCleaner:
    """
    Advanced text preprocessing with multiple cleaning strategies
    """

    def __init__(self, language: str = 'english', load_spacy: bool = True):
        self.language = language
        ensure_nltk_resources()
        self.lemmatizer = WordNetLemmatizer()
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words(language))

        self.nlp = None
        if load_spacy and spacy is not None:
            try:
                self.nlp = spacy.load('en_core_web_sm')
            except Exception:
                self.nlp = None

        # Extended emoji mapping dictionary
        self.emoji_map = {
            '😊': 'happy',
            '😃': 'joyful',
            '😄': 'smiling',
            '😁': 'grinning',
            '😆': 'laughing',
            '😅': 'relieved',
            '😂': 'laughing tears',
            '🤣': 'rolling laughter',
            '😇': 'innocent',
            '😍': 'loving',
            '🥰': 'affectionate',
            '😘': 'kissing',
            '😢': 'crying',
            '😭': 'sobbing',
            '😞': 'disappointed',
            '😔': 'sad',
            '😟': 'worried',
            '😕': 'confused',
            '🙁': 'frowning',
            '☹️': 'frowning',
            '😣': 'struggling',
            '😖': 'frustrated',
            '😫': 'tired',
            '😩': 'weary',
            '😠': 'angry',
            '😡': 'very angry',
            '🤬': 'cursing',
            '👿': 'devil',
            '💢': 'anger',
            '🔥': 'fire',
            '💣': 'bomb',
            '🔪': 'knife',
            '🔫': 'gun',
            '👊': 'fist',
            '🤜': 'right fist',
            '🤛': 'left fist',
            '☠️': 'skull',
            '💀': 'death',
            '😐': 'neutral',
            '😑': 'expressionless',
            '😶': 'speechless',
            '🤔': 'thinking',
            '🤨': 'raising eyebrow',
            '🙄': 'rolling eyes',
            '❤️': 'heart',
            '🧡': 'orange heart',
            '💛': 'yellow heart',
            '💚': 'green heart',
            '💙': 'blue heart',
            '💜': 'purple heart',
            '🖤': 'black heart',
            '🤍': 'white heart',
            '🤎': 'brown heart',
            '💔': 'broken heart',
            '❣️': 'heart exclamation',
            '💕': 'two hearts',
            '💞': 'revolving hearts',
            '💓': 'beating heart',
            '💗': 'growing heart',
            '👍': 'thumbs up',
            '👎': 'thumbs down',
            '👌': 'ok',
            '✌️': 'victory',
            '🤞': 'crossed fingers',
            '🤟': 'love gesture',
            '🤘': 'rock on',
            '🤙': 'call me',
            '👈': 'point left',
            '👉': 'point right',
            '👆': 'point up',
            '👇': 'point down',
            '🚩': 'flag',
            '🎌': 'crossed flags',
            '🏳️': 'white flag',
            '🏴': 'black flag',
            '🚫': 'prohibited',
            '⛔': 'no entry',
            '❌': 'wrong',
            '✅': 'correct',
            '💯': 'perfect',
            '🔞': 'adult content',
        }
        self.emoji_handler = EmojiHandler(extra_emoji_map=self.emoji_map)

        self.hate_indicators = [
            'hate', 'kill', 'die', 'death', 'murder', 'slaughter',
            'racist', 'sexist', 'homophobic', 'transphobic',
            'nazi', 'terrorist', 'bomb', 'attack', 'destroy',
            'burn', 'hang', 'shoot', 'stab', 'torture',
            'worthless', 'useless', 'stupid', 'idiot', 'moron',
            'retard', 'imbecile', 'fool', 'dumb', 'ignorant',
        ]

    def clean_text(self,
                   text: str,
                   remove_urls: bool = True,
                   remove_mentions: bool = True,
                   remove_hashtags: bool = True,
                   remove_numbers: bool = False,
                   convert_emojis: bool = True,
                   remove_emojis: bool = False,
                   lowercase: bool = True,
                   remove_punctuation: bool = True,
                   remove_extra_spaces: bool = True) -> str:
        """Comprehensive text cleaning with multiple options."""
        if not isinstance(text, str):
            text = '' if text is None else str(text)

        text = html.unescape(text)

        if remove_urls:
            text = re.sub(r'http\S+|www\S+|https\S+', ' ', text, flags=re.MULTILINE)

        if remove_mentions:
            text = re.sub(r'@\w+', ' ', text)

        if remove_hashtags:
            text = re.sub(r'#(\w+)', r'\1', text)

        if convert_emojis and not remove_emojis:
            text = self.convert_emojis_to_words(text)
        elif remove_emojis:
            text = emoji.replace_emoji(text, '')

        text = re.sub(r'<.*?>', ' ', text)

        if remove_numbers:
            text = re.sub(r'\d+', ' ', text)

        text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('utf-8')

        if lowercase:
            text = text.lower()

        if remove_punctuation:
            text = re.sub(r'[^\w\s]', ' ', text)

        if remove_extra_spaces:
            text = re.sub(r'\s+', ' ', text).strip()

        return text

    def convert_emojis_to_words(self, text: str) -> str:
        """Convert emojis to their word representations without splitting words."""
        return self.emoji_handler.convert_emojis(text)

    def preprocess_for_model(self,
                             text: str,
                             remove_stopwords: bool = False,
                             lemmatize: bool = True,
                             stem: bool = False,
                             max_length: Optional[int] = None) -> str:
        """Preprocess text specifically for model input."""
        text = self.clean_text(text)
        tokens = word_tokenize(text)

        if remove_stopwords:
            tokens = [t for t in tokens if t not in self.stop_words]

        if lemmatize:
            tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
        elif stem:
            tokens = [self.stemmer.stem(t) for t in tokens]

        if max_length and len(tokens) > max_length:
            tokens = tokens[:max_length]

        return ' '.join(tokens)

    def extract_sentences(self, text: str) -> List[str]:
        """Extract sentences from text."""
        if not isinstance(text, str):
            text = '' if text is None else str(text)
        return sent_tokenize(text)

    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract named entities using spaCy."""
        if not self.nlp:
            return {}

        doc = self.nlp(text)
        entities: Dict[str, List[str]] = {}
        for ent in doc.ents:
            entities.setdefault(ent.label_, []).append(ent.text)
        return entities

    def get_pos_tags(self, text: str) -> List[Tuple[str, str]]:
        """Get POS tags for text."""
        ensure_nltk_resources((('taggers/averaged_perceptron_tagger', 'averaged_perceptron_tagger'),))
        tokens = word_tokenize(text)
        return nltk.pos_tag(tokens)

    def detect_hate_indicators(self, text: str) -> List[str]:
        """Detect potential hate speech indicators using word boundaries."""
        text_lower = text.lower() if isinstance(text, str) else str(text).lower()
        return [
            indicator for indicator in self.hate_indicators
            if re.search(rf'\b{re.escape(indicator)}\b', text_lower)
        ]

    def calculate_readability(self, text: str) -> Dict[str, float]:
        """Calculate readability scores."""
        sentences = sent_tokenize(text)
        words = [w for w in word_tokenize(text) if any(c.isalnum() for c in w)]

        if not sentences or not words:
            return {}

        avg_sentence_length = len(words) / len(sentences)
        avg_word_length = sum(len(w) for w in words) / len(words)
        syllables = sum(self.count_syllables(w) for w in words)
        flesch = 206.835 - 1.015 * avg_sentence_length - 84.6 * (syllables / len(words))

        return {
            'sentence_count': len(sentences),
            'word_count': len(words),
            'avg_sentence_length': round(avg_sentence_length, 2),
            'avg_word_length': round(avg_word_length, 2),
            'flesch_reading_ease': round(flesch, 2),
        }

    def count_syllables(self, word: str) -> int:
        """Approximate syllable count for a word."""
        word = word.lower()
        count = 0
        vowels = 'aeiouy'

        if word and word[0] in vowels:
            count += 1

        for index in range(1, len(word)):
            if word[index] in vowels and word[index - 1] not in vowels:
                count += 1

        if word.endswith('e'):
            count -= 1
        if word.endswith('le') and len(word) > 2 and word[-3] not in vowels:
            count += 1
        if count <= 0:
            count = 1

        return count

    def augment_text(self, text: str, methods: Optional[List[str]] = None) -> List[str]:
        """Data augmentation using WordNet synonyms and random word swaps."""
        if methods is None:
            methods = ['synonym', 'noise']

        augmented = []
        words = text.split()

        if 'synonym' in methods and words:
            for i, word in enumerate(words):
                synsets = wordnet.synsets(word)
                synonyms = {
                    lemma.name().replace('_', ' ')
                    for syn in synsets
                    for lemma in syn.lemmas()
                    if lemma.name().lower() != word.lower()
                }
                if synonyms:
                    replacement = next(iter(sorted(synonyms)))
                    augmented.append(' '.join(words[:i] + [replacement] + words[i + 1:]))

        if 'noise' in methods and words:
            for _ in range(3):
                noisy = words.copy()
                if len(noisy) > 5:
                    del noisy[random.randint(0, len(noisy) - 1)]
                if len(noisy) > 1:
                    i, j = random.sample(range(len(noisy)), 2)
                    noisy[i], noisy[j] = noisy[j], noisy[i]
                augmented.append(' '.join(noisy))

        return augmented
