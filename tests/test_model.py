"""
Model, trainer, metrics, severity, and logger tests.
"""

import json
import os
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.model.build_model import build_bilstm_model, build_small_model, save_model
from src.model.advanced_model import AdvancedHateSpeechModel, PositionalEncodingLayer
from src.model.predict import HateSpeechPredictor
from src.model.trainer import AdvancedTrainer
from src.utils.logger import AdvancedLogger
from src.utils.metrics import MetricsTracker
from src.utils.severity import SeverityCalculator


class TestModelAndUtils(unittest.TestCase):
    """Test cases for model, trainer, metrics, severity, and logging."""

    def test_build_models_and_save_bare_filename(self):
        small = build_small_model(vocab_size=100, max_len=20)
        self.assertEqual(small.output_shape[-1], 3)

        bilstm = build_bilstm_model(vocab_size=100, max_len=20)
        self.assertEqual(bilstm.output_shape[-1], 3)

        with tempfile.TemporaryDirectory() as tmpdir:
            cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                save_model(small, 'bare_model.h5')
                self.assertTrue(os.path.exists('bare_model.h5'))
            finally:
                os.chdir(cwd)

    def test_transformer_model_build_and_serialize(self):
        import tensorflow as tf
        model = AdvancedHateSpeechModel.build_transformer(vocab_size=100, max_len=16)
        self.assertEqual(model.output_shape[-1], 3)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'transformer.h5')
            model.save(path)
            loaded = tf.keras.models.load_model(
                path, custom_objects={'PositionalEncodingLayer': PositionalEncodingLayer}
            )
            preds = loaded.predict(np.zeros((2, 16), dtype=np.int32), verbose=0)
            self.assertEqual(preds.shape, (2, 3))

    def test_advanced_trainer_evaluate_any_metric_count(self):
        X = np.random.randint(1, 50, size=(12, 10))
        y = np.eye(3)[np.array([0, 1, 2] * 4)]

        for builder in (build_small_model, build_bilstm_model):
            model = builder(vocab_size=60, max_len=10)
            trainer = AdvancedTrainer(model, model_name='test_eval')
            res = trainer.evaluate(X, y)
            self.assertIn('accuracy', res)
            self.assertIn('f1_score', res)
            self.assertEqual(len(res['confusion_matrix']), 3)

    def test_metrics_tracker_roc_curves(self):
        tracker = MetricsTracker()
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 2, 2])
        y_proba = np.array([
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.7, 0.2, 0.1],
            [0.2, 0.3, 0.5],
            [0.1, 0.2, 0.7],
        ])
        metrics = tracker.compute_metrics(y_true, y_pred, y_proba)
        self.assertAlmostEqual(metrics['accuracy'], 5 / 6, places=4)

        with tempfile.TemporaryDirectory() as tmpdir:
            roc_path = os.path.join(tmpdir, 'roc.png')
            tracker.plot_roc_curves(y_true, y_proba, ['Hate', 'Offensive', 'Neutral'], save_path=roc_path)
            self.assertTrue(os.path.exists(roc_path))

    def test_severity_calculator_and_risk_factors(self):
        calc = SeverityCalculator()
        # One high-confidence Hate sentence shouldn't be diluted by another lower-confidence Hate sentence
        sents = [
            {'class': 'Hate', 'confidence': 0.95},
            {'class': 'Hate', 'confidence': 0.55},
        ]
        self.assertEqual(calc.calculate_severity(sents), 'High')

        risks = calc.analyze_risk_factors(
            [{'class': 'Offensive', 'confidence': 0.85}],
            hate_emojis=['😡'],
        )
        self.assertTrue(risks['offensive_language'])
        self.assertTrue(risks['emoji_threats'])

    def test_logger_does_not_leak_ansi_to_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            adv = AdvancedLogger(name='audit_test', log_dir=tmpdir)
            adv.log_with_context('info', 'clean log entry', request_id='req-1')
            for handler in adv.get_logger().handlers:
                handler.flush()
                handler.close()

            with open(os.path.join(tmpdir, 'audit_test.log'), 'r', encoding='utf-8') as f:
                plain_text = f.read()
            self.assertNotIn('\033[', plain_text)
            self.assertIn('clean log entry', plain_text)

            with open(os.path.join(tmpdir, 'audit_test_json.log'), 'r', encoding='utf-8') as f:
                json_entry = json.loads(f.readline())
            self.assertEqual(json_entry['level'], 'INFO')
            self.assertEqual(json_entry['context']['request_id'], 'req-1')

    def test_predictor_inference_and_punctuation_sanitization(self):
        predictor = HateSpeechPredictor()
        self.assertIsNotNone(predictor.model)

        neutral = predictor.analyze("I really enjoyed the movie. The acting was fantastic.")
        self.assertEqual(neutral['overall_class'], 'Neutral')

        offensive = predictor.analyze("fuck of idiot you don't try to angry me")
        self.assertIn(offensive['overall_class'], ('Hate', 'Offensive'))

        sanitized = predictor.clean_text("You idiot!", severity='soft')
        self.assertEqual(sanitized, "You silly person!")
        multi_word = predictor.clean_text("Stop calling him camel jockey!", severity='medium')
        self.assertEqual(multi_word, "Stop calling him person!")


if __name__ == '__main__':
    unittest.main()
