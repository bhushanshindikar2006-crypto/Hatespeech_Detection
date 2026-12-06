"""
Batch processing for multiple texts
"""

import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Any, Generator, Optional, Callable
import numpy as np
import pandas as pd
from .advanced_cleaner import AdvancedTextCleaner

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


class BatchProcessor:
    """
    Process multiple texts in batch with parallel execution
    """

    def __init__(self, num_workers: Optional[int] = None):
        self.num_workers = num_workers or mp.cpu_count()
        self.cleaner = AdvancedTextCleaner(load_spacy=False)

    def process_batch(self,
                      texts: List[str],
                      preprocessing_fn: Optional[Callable[[str], Any]] = None,
                      batch_size: int = 32,
                      use_parallel: bool = True) -> List[Any]:
        """Process a batch of texts safely across platforms."""
        if preprocessing_fn is None:
            preprocessing_fn = self.cleaner.preprocess_for_model

        if not texts:
            return []

        results: List[Any] = []
        if use_parallel and len(texts) > batch_size:
            chunks = [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]
            with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
                for chunk_res in tqdm(
                    executor.map(lambda c: [preprocessing_fn(t) for t in c], chunks),
                    total=len(chunks),
                    desc="Processing batches",
                ):
                    results.extend(chunk_res)
        else:
            for text in tqdm(texts, desc="Processing texts"):
                results.append(preprocessing_fn(text))

        return results

    def _process_chunk(self, texts: List[str], preprocessing_fn: Callable[[str], Any]) -> List[Any]:
        """Process a chunk of texts."""
        return [preprocessing_fn(text) for text in texts]

    def process_dataframe(self,
                          df: pd.DataFrame,
                          text_column: str,
                          label_column: Optional[str] = None,
                          batch_size: int = 32) -> pd.DataFrame:
        """Process a DataFrame containing texts."""
        result_df = df.copy()
        text_series = result_df[text_column].fillna('').astype(str)

        processed = self.process_batch(text_series.tolist(), batch_size=batch_size)
        result_df['processed_text'] = processed
        result_df['text_length'] = text_series.str.len()
        result_df['word_count'] = text_series.str.split().str.len()
        result_df['hate_indicator_count'] = [
            len(self.cleaner.detect_hate_indicators(text))
            for text in tqdm(text_series, desc="Detecting hate indicators")
        ]

        return result_df

    def stream_process(self,
                       text_generator: Generator[str, None, None],
                       batch_size: int = 32) -> Generator[Any, None, None]:
        """Process streaming data in fixed-size batches."""
        batch: List[str] = []

        for text in text_generator:
            batch.append(text)
            if len(batch) >= batch_size:
                for result in self.process_batch(batch, use_parallel=False):
                    yield result
                batch = []

        if batch:
            for result in self.process_batch(batch, use_parallel=False):
                yield result

    def analyze_batch_statistics(self, texts: List[str]) -> Dict[str, Any]:
        """Generate statistics for a batch of texts."""
        if not texts:
            return {
                'total_texts': 0,
                'total_characters': 0,
                'total_words': 0,
                'avg_length': 0.0,
                'std_length': 0.0,
                'min_length': 0,
                'max_length': 0,
                'avg_words': 0.0,
                'total_hate_indicators': 0,
                'texts_with_emojis': 0,
                'avg_hate_indicators': 0.0,
                'max_hate_indicators': 0,
                'total_emojis': 0,
                'avg_emojis': 0.0,
            }

        str_texts = ['' if t is None else str(t) for t in texts]
        lengths = [len(t) for t in str_texts]
        word_counts = [len(t.split()) for t in str_texts]

        stats: Dict[str, Any] = {
            'total_texts': len(str_texts),
            'total_characters': int(sum(lengths)),
            'total_words': int(sum(word_counts)),
            'avg_length': float(np.mean(lengths)),
            'std_length': float(np.std(lengths)),
            'min_length': int(min(lengths)),
            'max_length': int(max(lengths)),
            'avg_words': float(np.mean(word_counts)),
            'total_hate_indicators': 0,
            'texts_with_emojis': 0,
        }

        hate_counts = []
        emoji_counts = []
        for text in tqdm(str_texts, desc="Analyzing"):
            hate_counts.append(len(self.cleaner.detect_hate_indicators(text)))
            emoji_count = len([c for c in text if c in self.cleaner.emoji_map])
            emoji_counts.append(emoji_count)
            if emoji_count > 0:
                stats['texts_with_emojis'] += 1

        stats['total_hate_indicators'] = int(sum(hate_counts))
        stats['avg_hate_indicators'] = float(np.mean(hate_counts))
        stats['max_hate_indicators'] = int(max(hate_counts))
        stats['total_emojis'] = int(sum(emoji_counts))
        stats['avg_emojis'] = float(np.mean(emoji_counts))

        return stats
