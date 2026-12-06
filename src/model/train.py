"""
Training script for hate speech detection model.
"""

import os
from pathlib import Path
from typing import Optional, Dict, Any
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout, SpatialDropout1D
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

from src.preprocessing.data_loader import DataLoader
from .trainer import AdvancedTrainer


def train_model(model, X_train, y_train, X_val, y_val, epochs: int = 10, batch_size: int = 32):
    """Train an existing Keras model via AdvancedTrainer."""
    trainer = AdvancedTrainer(model)
    return trainer.train(X_train, y_train, X_val, y_val, epochs=epochs, batch_size=batch_size)


def main(
    dataset_name: str = 'davidson',
    max_words: int = int(os.getenv('MAX_WORDS', 10000)),
    max_len: int = int(os.getenv('MAX_LEN', 100)),
    embedding_dim: int = int(os.getenv('EMBEDDING_DIM', 128)),
    lstm_units: int = int(os.getenv('LSTM_UNITS', 64)),
    batch_size: int = int(os.getenv('BATCH_SIZE', 32)),
    epochs: int = int(os.getenv('EPOCHS', 10)),
    model_save_path: str = os.getenv('MODEL_SAVE_PATH', 'models/hatespeech_model.h5'),
    tokenizer_save_path: str = os.getenv('TOKENIZER_SAVE_PATH', 'models/tokenizer.pkl'),
) -> Optional[Dict[str, Any]]:
    """Run end-to-end data loading, preprocessing, training, evaluation, and artifact export."""
    loader = DataLoader(max_words=max_words, max_len=max_len, dataset_name=dataset_name)
    texts, labels = loader.load_dataset(dataset_name)

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = loader.prepare_data(
        texts, labels, test_size=0.2, val_size=0.1
    )

    y_train_idx = np.argmax(y_train, axis=1)
    unique_classes = np.unique(y_train_idx)
    raw_weights = compute_class_weight('balanced', classes=unique_classes, y=y_train_idx)
    # Dampen inverse-frequency weights with square root to lift minority Hate recall without harming precision.
    class_weights = {int(c): float(np.sqrt(w)) for c, w in zip(unique_classes, raw_weights)}

    model = Sequential([
        Embedding(max_words, embedding_dim, input_length=max_len, name='embedding'),
        SpatialDropout1D(0.2, name='spatial_dropout'),
        Bidirectional(LSTM(lstm_units, dropout=0.2), name='bidirectional'),
        Dense(64, activation='relu', name='dense'),
        Dropout(0.3, name='dropout'),
        Dense(3, activation='softmax', name='dense_1'),
    ])
    model.compile(
        optimizer=Adam(learning_rate=float(os.getenv('LEARNING_RATE', 0.001))),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-5, verbose=1),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    Path(model_save_path).parent.mkdir(parents=True, exist_ok=True)
    model.save(model_save_path)
    loader.save_tokenizer(tokenizer_save_path)

    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Model saved to {model_save_path} | Tokenizer saved to {tokenizer_save_path}")
    print(f"Test Loss: {loss:.4f} | Test Accuracy: {accuracy:.4f}")

    return {
        'model': model,
        'tokenizer': loader.tokenizer,
        'history': history.history,
        'test_loss': float(loss),
        'test_accuracy': float(accuracy),
    }


__all__ = ['main', 'train_model']

if __name__ == '__main__':
    main()
