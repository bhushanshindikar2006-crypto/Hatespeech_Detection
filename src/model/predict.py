"""
Prediction module for hate speech detection
"""

import argparse
import json
import re
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from src.preprocessing.text_cleaner import TextCleaner
from src.preprocessing.data_loader import DataLoader
from src.model.build_model import load_model
from src.utils.dictionary import get_cleaning_dict, get_severity_replacement
from src.utils.severity import SeverityCalculator


class HateSpeechPredictor:
    """Main predictor class for hate speech detection."""

    def __init__(self,
                 model_path: str = 'models/hatespeech_model.h5',
                 tokenizer_path: str = 'models/tokenizer.pkl'):
        self.cleaner = TextCleaner()
        self.data_loader = DataLoader()
        self.model = load_model(model_path)
        self.tokenizer_loaded = False
        try:
            self.data_loader.load_tokenizer(tokenizer_path)
            self.tokenizer_loaded = True
        except FileNotFoundError:
            self.tokenizer_loaded = False

        self.class_names = ['Hate', 'Offensive', 'Neutral']
        self.cleaning_dict = get_cleaning_dict()
        self.severity_calculator = SeverityCalculator()

    def _ensure_ready(self) -> None:
        if self.model is None or not self.tokenizer_loaded:
            raise RuntimeError(
                "Model or tokenizer is not loaded. Train the model first with `python -m src.model.train`."
            )

    def predict_sentence(self,
                         sentence: str,
                         remove_stopwords: Optional[bool] = None,
                         lemmatize: Optional[bool] = None) -> Dict[str, Any]:
        """Predict class for a single sentence."""
        self._ensure_ready()
        prepared = self.data_loader.prepare_single_text(
            sentence,
            remove_stopwords=remove_stopwords,
            lemmatize=lemmatize,
        )
        predictions = self.model.predict(prepared, verbose=0)[0]

        class_idx = int(np.argmax(predictions))
        confidence = float(predictions[class_idx])

        return {
            'text': sentence,
            'class': self.class_names[class_idx],
            'class_idx': class_idx,
            'confidence': confidence,
            'probabilities': {
                self.class_names[i]: float(predictions[i])
                for i in range(len(self.class_names))
            },
        }

    def predict_text(self,
                     text: str,
                     remove_stopwords: Optional[bool] = None,
                     lemmatize: Optional[bool] = None) -> List[Dict[str, Any]]:
        """Predict for entire text sentence by sentence."""
        sentences = self.cleaner.extract_sentences(text)
        results = []
        for sentence in sentences:
            if sentence.strip():
                results.append(
                    self.predict_sentence(
                        sentence,
                        remove_stopwords=remove_stopwords,
                        lemmatize=lemmatize,
                    )
                )
        return results

    def calculate_severity(self,
                           sentence_results: List[Dict],
                           hate_emojis: Optional[List[str]] = None) -> str:
        """Calculate overall severity based on sentence predictions and emojis."""
        return self.severity_calculator.calculate_severity(
            sentence_results, hate_emojis=hate_emojis
        )

    def clean_text(self, text: str, severity: str = 'medium') -> str:
        """Sanitize single words and multi-word phrases based on severity while preserving punctuation."""
        if not isinstance(text, str):
            text = '' if text is None else str(text)

        cleaning_dict = get_cleaning_dict()
        if not cleaning_dict:
            return text

        terms = sorted(cleaning_dict.keys(), key=len, reverse=True)
        pattern = re.compile(r'\b(?:' + '|'.join(re.escape(t) for t in terms) + r')\b', re.IGNORECASE)
        return pattern.sub(lambda m: get_severity_replacement(m.group(0), severity), text)

    def get_overall_classification(self, sentence_results: List[Dict]) -> Tuple[str, float]:
        """Get overall classification prioritizing Hate > Offensive > Neutral when tied or strongly present."""
        if not sentence_results:
            return "Neutral", 0.0

        class_counts = {'Hate': 0, 'Offensive': 0, 'Neutral': 0}
        class_confidences: Dict[str, List[float]] = {'Hate': [], 'Offensive': [], 'Neutral': []}

        for result in sentence_results:
            cls = result['class']
            class_counts[cls] = class_counts.get(cls, 0) + 1
            class_confidences.setdefault(cls, []).append(float(result['confidence']))

        # If explicit high-confidence Hate is present in multi-sentence text, don't let neutral filler mask it.
        if class_counts['Hate'] > 0 and max(class_confidences['Hate']) >= 0.7:
            return 'Hate', float(np.mean(class_confidences['Hate']))

        priority = {'Hate': 3, 'Offensive': 2, 'Neutral': 1}
        majority_class = max(
            class_counts.keys(),
            key=lambda c: (class_counts[c], priority.get(c, 0)),
        )
        confs = class_confidences[majority_class]
        avg_confidence = float(np.mean(confs)) if confs else 0.0
        return majority_class, avg_confidence

    def analyze(self,
                text: str,
                severity_mode: str = 'medium',
                remove_stopwords: Optional[bool] = None,
                lemmatize: Optional[bool] = None) -> Dict[str, Any]:
        """Complete analysis pipeline."""
        hate_emojis = self.cleaner.detect_hate_emojis(text)
        sentence_results = self.predict_text(
            text,
            remove_stopwords=remove_stopwords,
            lemmatize=lemmatize,
        )
        overall_class, overall_confidence = self.get_overall_classification(sentence_results)
        severity = self.calculate_severity(sentence_results, hate_emojis=hate_emojis)
        cleaned_text = self.clean_text(text, severity_mode)

        return {
            'original_text': text,
            'overall_class': overall_class,
            'overall_confidence': float(overall_confidence),
            'severity': severity,
            'sentence_results': sentence_results,
            'hate_emojis_detected': [str(e) for e in hate_emojis] if hate_emojis else [],
            'cleaned_text': cleaned_text,
        }

    def analyze_batch(self, texts: List[str], severity_mode: str = 'medium') -> List[Dict[str, Any]]:
        """Analyze multiple texts in batch."""
        results = []
        for text in texts:
            try:
                results.append(self.analyze(text, severity_mode))
            except Exception as e:
                results.append({
                    'original_text': text,
                    'error': str(e),
                    'overall_class': 'Error',
                    'overall_confidence': 0.0,
                    'severity': 'Unknown',
                    'sentence_results': [],
                    'hate_emojis_detected': [],
                    'cleaned_text': '',
                })
        return results

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        if self.model is None:
            return {'status': 'No model loaded'}

        return {
            'status': 'Model loaded',
            'input_shape': self.model.input_shape,
            'output_shape': self.model.output_shape,
            'num_layers': len(self.model.layers),
            'class_names': self.class_names,
        }


def numpy_to_python(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: numpy_to_python(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [numpy_to_python(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(numpy_to_python(item) for item in obj)
    return obj


_default_predictor: Optional[HateSpeechPredictor] = None


def get_default_predictor() -> HateSpeechPredictor:
    """Lazy accessor for a shared HateSpeechPredictor instance."""
    global _default_predictor
    if _default_predictor is None:
        _default_predictor = HateSpeechPredictor()
    return _default_predictor


def main() -> None:
    """CLI entrypoint for predicting hate speech on input text."""
    parser = argparse.ArgumentParser(description='Predict hate speech for input text.')
    parser.add_argument('text', nargs='?', help='Text to analyze')
    parser.add_argument('--severity', default='medium', choices=['soft', 'medium', 'strict'])
    args = parser.parse_args()

    text = args.text
    if not text:
        text = input('Enter text to analyze: ')

    predictor = get_default_predictor()
    result = predictor.analyze(text, severity_mode=args.severity)
    print(json.dumps(numpy_to_python(result), indent=2))


if __name__ == '__main__':
    main()
