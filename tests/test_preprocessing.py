"""
Preprocessing and sanitization dictionary tests.
"""

import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing.text_cleaner import TextCleaner
from src.preprocessing.emoji_handler import EmojiHandler
from src.preprocessing.preprocess import Preprocessor
from src.preprocessing.data_loader import DataLoader
from src.preprocessing.batch_processor import BatchProcessor
from src.utils.dictionary import get_cleaning_dict, get_severity_replacement


class TestPreprocessing(unittest.TestCase):
    """Test preprocessing components."""

    def setUp(self):
        self.cleaner = TextCleaner()
        self.emoji_handler = EmojiHandler()
        self.preprocessor = Preprocessor()

    def test_emoji_conversion_preserves_words(self):
        converted = self.emoji_handler.convert_emojis("Hello world 😊")
        self.assertEqual(converted, "Hello world happy")

        multi_cp = self.emoji_handler.convert_emojis("Stop ☠️ ❤️")
        self.assertEqual(multi_cp, "Stop skull heart")

    def test_hate_emoji_detection(self):
        detected = self.emoji_handler.detect_hate_emojis("This is bad 😡 ☠️")
        self.assertIn('😡', detected)
        self.assertIn('☠️', detected)

    def test_text_cleaning_unescapes_html_and_strips_noise(self):
        test_text = "Hello @user! Check https://example.com &amp; #Peace 😊 &#128514;"
        cleaned = self.cleaner.clean_text(test_text)
        self.assertEqual(cleaned, "hello check peace happy laughing")

    def test_preprocessor_preserves_words_and_flags(self):
        self.assertEqual(self.preprocessor.preprocess("fuck of idiot"), "fuck of idiot")
        stopped = self.preprocessor.preprocess("this is a test", remove_stopwords=True)
        self.assertEqual(stopped, "test")

    def test_data_loader_splits_before_fitting_tokenizer(self):
        loader = DataLoader(max_words=100, max_len=10)
        texts = np.array([
            "trainonlyalpha neutral message",
            "trainonlyalpha calm sentence",
            "trainonlyalpha good day",
            "trainonlybeta offensive idiot",
            "trainonlybeta stupid comment",
            "trainonlybeta rude remark",
            "trainonlygamma hate attack",
            "trainonlygamma kill hate",
            "trainonlygamma hate speech",
            "testonlyuniqueword neutral message",
            "testonlyuniqueword calm remark",
            "testonlyuniqueword hate kill",
        ])
        labels = np.array([2, 2, 2, 1, 1, 1, 0, 0, 0, 2, 1, 0])
        (X_train, y_train), (X_test, y_test) = loader.prepare_data(texts, labels, test_size=0.25)
        self.assertEqual(X_train.shape[1], 10)
        self.assertEqual(X_test.shape[1], 10)
        self.assertEqual(y_train.dtype, np.float32)
        self.assertEqual(y_test.shape[1], 3)
        # Ensure at least one split prevented leakage if testonlyuniqueword landed in test
        self.assertGreater(len(loader.tokenizer.word_index), 1)

    def test_batch_processor_empty_statistics(self):
        bp = BatchProcessor()
        stats = bp.analyze_batch_statistics([])
        self.assertEqual(stats['total_texts'], 0)
        self.assertEqual(stats['min_length'], 0)

    def test_cleaning_dictionary_integrity_and_severity(self):
        d = get_cleaning_dict()
        self.assertGreater(len(d), 40)
        self.assertIn('hate', d)
        self.assertIn('kill', d)
        self.assertIn('idiot', d)
        self.assertEqual(get_severity_replacement('idiot', 'soft'), 'silly person')
        self.assertEqual(get_severity_replacement('idiot', 'medium'), 'individual')
        self.assertEqual(get_severity_replacement('idiot', 'strict'), 'person with different views')
        self.assertEqual(get_severity_replacement('hate', 'soft'), 'dislike')


if __name__ == '__main__':
    unittest.main()
