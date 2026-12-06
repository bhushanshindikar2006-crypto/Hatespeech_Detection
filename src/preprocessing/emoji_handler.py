"""
Emoji handling utilities
"""

import re
from typing import List, Dict, Optional
import emoji

DEFAULT_EMOJI_MAP: Dict[str, str] = {
    '😊': 'happy',
    '😃': 'joyful',
    '😄': 'smiling',
    '😁': 'grinning',
    '😆': 'laughing',
    '😅': 'relieved',
    '😂': 'laughing',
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
    '☠️': 'skull',
    '💀': 'death',
    '❤️': 'heart',
    '💔': 'broken heart',
    '👍': 'thumbs up',
    '👎': 'thumbs down',
    '👌': 'ok',
    '✌️': 'victory',
    '🤞': 'crossed fingers',
}

DEFAULT_HATE_EMOJIS: List[str] = ['😡', '🤬', '👿', '💢', '🔥', '💣', '🔪', '🔫', '👊', '☠️', '💀']


class EmojiHandler:
    """Handle emoji conversion and detection"""

    def __init__(self, extra_emoji_map: Optional[Dict[str, str]] = None):
        self.emoji_map = dict(DEFAULT_EMOJI_MAP)
        if extra_emoji_map:
            self.emoji_map.update(extra_emoji_map)
        self.hate_emojis = list(DEFAULT_HATE_EMOJIS)

    def _lookup_emoji_word(self, chars: str, data_dict: Optional[Dict[str, str]] = None) -> str:
        """Map an emoji token to a readable space-padded phrase."""
        if chars in self.emoji_map:
            return f" {self.emoji_map[chars]} "
        stripped = chars.rstrip('\ufe0f')
        if stripped in self.emoji_map:
            return f" {self.emoji_map[stripped]} "

        label = data_dict.get('en') if data_dict else None
        if not label:
            demoji = emoji.demojize(chars)
            label = demoji if demoji != chars else ''
        if label:
            phrase = label.strip(':').replace('_', ' ').replace('-', ' ')
            return f" {phrase} "
        return chars

    def convert_emojis(self, text: str) -> str:
        """Convert emojis to their word meanings without splitting regular words."""
        if not isinstance(text, str):
            text = str(text)
        converted = emoji.replace_emoji(text, replace=self._lookup_emoji_word)
        return re.sub(r'\s+', ' ', converted).strip()

    def detect_hate_emojis(self, text: str) -> List[str]:
        """Detect hate-related emojis in text."""
        if not isinstance(text, str):
            text = str(text)
        return [
            emoji_char for emoji_char in self.hate_emojis
            if emoji_char in text or emoji_char.rstrip('\ufe0f') in text
        ]

    def remove_emojis(self, text: str) -> str:
        """Remove all emojis from text."""
        if not isinstance(text, str):
            text = str(text)
        return emoji.replace_emoji(text, '')
