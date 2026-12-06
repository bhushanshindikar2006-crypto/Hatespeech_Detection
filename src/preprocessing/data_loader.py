"""
Data loading and preprocessing module
"""

from pathlib import Path
from typing import Tuple, Optional, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import to_categorical
from .preprocess import Preprocessor as BasePreprocessor
from .text_cleaner import TextCleaner


class DataLoader:
    """Main data loading class"""

    def __init__(self,
                 max_words: int = 10000,
                 max_len: int = 100,
                 dataset_name: str = 'davidson'):
        self.max_words = max_words
        self.max_len = max_len
        self.dataset_name = dataset_name
        self.tokenizer = Tokenizer(num_words=max_words, oov_token='<OOV>')
        self.cleaner = TextCleaner()
        self.preprocessor = BasePreprocessor()
        self.label_map = {0: 'Hate', 1: 'Offensive', 2: 'Neutral'}

        self.base_dir = Path(__file__).parent.parent.parent / 'data'
        self.raw_dir = self.base_dir / 'raw'
        self.processed_dir = self.base_dir / 'processed'
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        self.datasets = {
            'davidson': {
                'path': self.raw_dir / 'labeled_data.csv',
                'text_col': 'tweet',
                'label_col': 'class',
                'description': 'Davidson hate speech dataset',
            },
            'custom': {
                'path': self.raw_dir / 'custom_dataset.csv',
                'text_col': 'text',
                'label_col': 'label',
                'description': 'Custom dataset',
            },
        }

    def load_dataset(self, dataset_name: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Load dataset from file."""
        if dataset_name is None:
            dataset_name = self.dataset_name

        if dataset_name not in self.datasets:
            raise ValueError(
                f"Dataset {dataset_name} not found. Available: {list(self.datasets.keys())}"
            )

        dataset_info = self.datasets[dataset_name]
        filepath = dataset_info['path']

        if not filepath.exists():
            alt_path = Path('data/raw') / dataset_info['path'].name
            if alt_path.exists():
                filepath = alt_path
            else:
                raise FileNotFoundError(f"Dataset not found at {filepath} or {alt_path}")

        df = pd.read_csv(filepath)
        print(f"Loaded dataset from {filepath} with shape {df.shape}")

        texts = df[dataset_info['text_col']].fillna('').astype(str).values
        labels = df[dataset_info['label_col']].values

        unique, counts = np.unique(labels, return_counts=True)
        print("Class distribution:")
        for label, count in zip(unique, counts):
            class_name = self.label_map.get(label, f'Class {label}')
            print(f"  {class_name}: {count} ({count / len(labels) * 100:.1f}%)")

        return texts, labels

    def _encode_texts(self, texts: list) -> np.ndarray:
        """Convert cleaned text strings into padded token index sequences."""
        sequences = self.tokenizer.texts_to_sequences(texts)
        return pad_sequences(sequences, maxlen=self.max_len, padding='post', truncating='post')

    def prepare_data(self,
                     X: np.ndarray,
                     y: np.ndarray,
                     test_size: float = 0.2,
                     val_size: Optional[float] = None) -> Tuple:
        """Prepare train/(val)/test splits while fitting tokenizer on train split only."""
        y_arr = np.asarray(y, dtype=int)
        num_classes = max(len(self.label_map), int(np.max(y_arr)) + 1)
        y_cat = to_categorical(y_arr, num_classes=num_classes).astype(np.float32)

        X_cleaned = np.array(
            self.preprocessor.preprocess_batch([str(text) for text in X]),
            dtype=object,
        )

        if val_size:
            X_temp, X_test_text, y_temp, y_test = train_test_split(
                X_cleaned, y_cat, test_size=test_size, random_state=42, stratify=y_arr
            )
            val_ratio = val_size / (1 - test_size)
            X_train_text, X_val_text, y_train, y_val = train_test_split(
                X_temp,
                y_temp,
                test_size=val_ratio,
                random_state=42,
                stratify=np.argmax(y_temp, axis=1),
            )

            self.tokenizer.fit_on_texts(X_train_text.tolist())
            X_train = self._encode_texts(X_train_text.tolist())
            X_val = self._encode_texts(X_val_text.tolist())
            X_test = self._encode_texts(X_test_text.tolist())
            return (X_train, y_train), (X_val, y_val), (X_test, y_test)

        X_train_text, X_test_text, y_train, y_test = train_test_split(
            X_cleaned, y_cat, test_size=test_size, random_state=42, stratify=y_arr
        )
        self.tokenizer.fit_on_texts(X_train_text.tolist())
        X_train = self._encode_texts(X_train_text.tolist())
        X_test = self._encode_texts(X_test_text.tolist())
        return (X_train, y_train), (X_test, y_test)

    def save_tokenizer(self, path: Union[str, Path]) -> None:
        """Save tokenizer to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.tokenizer, path)

    def load_tokenizer(self, path: Union[str, Path]):
        """Load tokenizer from disk."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Tokenizer file not found at {path}")
        self.tokenizer = joblib.load(path)
        return self.tokenizer

    def prepare_single_text(self,
                            text: str,
                            remove_stopwords: Optional[bool] = None,
                            lemmatize: Optional[bool] = None) -> np.ndarray:
        """Prepare a single text string for model prediction."""
        text_cleaned = self.preprocessor.preprocess(
            text,
            remove_stopwords=remove_stopwords,
            lemmatize=lemmatize,
        )
        return self._encode_texts([text_cleaned])


# Backward compatibility aliases
Preprocessor = BasePreprocessor
DataPreprocessor = BasePreprocessor
