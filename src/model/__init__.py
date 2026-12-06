"""
Model module initialization
"""

from .build_model import build_bilstm_model, load_model, save_model, build_small_model, build_deep_model
from .advanced_model import AdvancedHateSpeechModel
from .trainer import AdvancedTrainer
from .evaluate import evaluate_model, plot_confusion_matrix, plot_training_history, save_evaluation_results


def train_main(*args, **kwargs):
    """Lazily invoke training entrypoint so `python -m src.model.train` emits no RuntimeWarning."""
    from .train import main
    return main(*args, **kwargs)


def train_model(*args, **kwargs):
    """Lazily invoke model training wrapper."""
    from .train import train_model as _train_model
    return _train_model(*args, **kwargs)


def __getattr__(name: str):
    """Lazily expose predictor symbols so `python -m src.model.predict` emits no RuntimeWarning."""
    if name in {'HateSpeechPredictor', 'get_default_predictor'}:
        from . import predict
        return getattr(predict, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    'build_bilstm_model',
    'load_model',
    'save_model',
    'build_small_model',
    'build_deep_model',
    'AdvancedHateSpeechModel',
    'HateSpeechPredictor',
    'get_default_predictor',
    'train_main',
    'train_model',
    'AdvancedTrainer',
    'evaluate_model',
    'plot_confusion_matrix',
    'plot_training_history',
    'save_evaluation_results',
]


