"""
Basic Bi-LSTM model builder
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
import os

def build_bilstm_model(vocab_size: int, 
                       max_len: int, 
                       embedding_dim: int = 128, 
                       lstm_units: int = 64,
                       num_classes: int = 3,
                       dropout_rate: float = 0.3) -> tf.keras.Model:
    """
    Build a Bidirectional LSTM model for hate speech classification
    """
    model = Sequential([
        Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            input_length=max_len,
            embeddings_regularizer=l2(1e-4),
            name='embedding_layer'
        ),
        Bidirectional(
            LSTM(
                units=lstm_units,
                return_sequences=False,
                dropout=dropout_rate,
                recurrent_dropout=dropout_rate,
                kernel_regularizer=l2(1e-4)
            ),
            name='bilstm_layer'
        ),
        Dropout(dropout_rate, name='dropout_1'),
        Dense(
            units=64,
            activation='relu',
            kernel_regularizer=l2(1e-4),
            name='dense_layer'
        ),
        Dense(
            units=num_classes,
            activation='softmax',
            name='output_layer'
        )
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=[
            'accuracy',
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall'),
            tf.keras.metrics.AUC(name='auc')
        ]
    )
    
    return model

def load_model(model_path: str = 'models/hatespeech_model.h5') -> tf.keras.Model:
    """
    Load a trained model from disk
    
    Args:
        model_path: Path to the saved model file
    
    Returns:
        Loaded Keras model
    """
    if not os.path.exists(model_path):
        print(f"⚠️ Model not found at {model_path}")
        return None
    
    try:
        model = tf.keras.models.load_model(model_path)
        print(f"✅ Model loaded from {model_path}")
        return model
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None

def save_model(model: tf.keras.Model, path: str = 'models/hatespeech_model.h5'):
    """Save trained model to disk"""
    dirname = os.path.dirname(path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    model.save(path)
    print(f"✅ Model saved to {path}")

def build_small_model(vocab_size: int, max_len: int) -> tf.keras.Model:
    """Build a smaller, faster model for prototyping"""
    model = Sequential([
        Embedding(vocab_size, 64, input_length=max_len),
        Bidirectional(LSTM(32)),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dense(3, activation='softmax')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def build_deep_model(vocab_size: int, max_len: int) -> tf.keras.Model:
    """Build a deeper model for complex patterns"""
    model = Sequential([
        Embedding(vocab_size, 256, input_length=max_len),
        Bidirectional(LSTM(128, return_sequences=True)),
        Bidirectional(LSTM(64)),
        Dropout(0.4),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dense(3, activation='softmax')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.0005),
        loss='categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )
    
    return model