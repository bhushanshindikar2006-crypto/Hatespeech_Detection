"""
Advanced model architectures for hate speech detection
"""

import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input, Embedding, LSTM, Bidirectional, Dense, Dropout,
    Conv1D, MaxPooling1D, GlobalMaxPooling1D, Concatenate,
    MultiHeadAttention, LayerNormalization, GlobalAveragePooling1D, Add, Layer
)
from tensorflow.keras.regularizers import l2


class PositionalEncodingLayer(Layer):
    """Serializable positional embedding layer for Transformer models."""

    def __init__(self, max_len: int, embedding_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.max_len = max_len
        self.embedding_dim = embedding_dim
        self.pos_emb = Embedding(input_dim=max_len, output_dim=embedding_dim)

    def call(self, inputs):
        seq_len = tf.shape(inputs)[1]
        positions = tf.range(start=0, limit=seq_len, delta=1)
        return inputs + self.pos_emb(positions)

    def get_config(self):
        config = super().get_config()
        config.update({'max_len': self.max_len, 'embedding_dim': self.embedding_dim})
        return config


class AdvancedHateSpeechModel:
    """
    Multiple advanced model architectures for comparison
    """
    
    @staticmethod
    def build_bilstm_attention(vocab_size: int,
                               max_len: int,
                               embedding_dim: int = 128,
                               lstm_units: int = 64,
                               num_heads: int = 4,
                               num_classes: int = 3) -> Model:
        """
        BiLSTM with Attention mechanism
        """
        # Input
        inputs = Input(shape=(max_len,))
        
        # Embedding
        embedding = Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            input_length=max_len,
            embeddings_regularizer=l2(1e-4)
        )(inputs)
        
        # Bidirectional LSTM
        bilstm = Bidirectional(LSTM(lstm_units, return_sequences=True))(embedding)
        
        # Self-Attention
        attention = MultiHeadAttention(
            num_heads=num_heads,
            key_dim=lstm_units * 2
        )(bilstm, bilstm)
        
        # Add & Norm
        attention = Add()([bilstm, attention])
        attention = LayerNormalization()(attention)
        
        # Global pooling
        pooled = GlobalAveragePooling1D()(attention)
        
        # Dense layers
        dense1 = Dense(128, activation='relu', kernel_regularizer=l2(1e-4))(pooled)
        dropout1 = Dropout(0.3)(dense1)
        
        dense2 = Dense(64, activation='relu', kernel_regularizer=l2(1e-4))(dropout1)
        dropout2 = Dropout(0.3)(dense2)
        
        # Output
        outputs = Dense(num_classes, activation='softmax')(dropout2)
        
        model = Model(inputs=inputs, outputs=outputs)
        return model
    
    @staticmethod
    def build_cnn_lstm(vocab_size: int,
                       max_len: int,
                       embedding_dim: int = 128,
                       lstm_units: int = 64,
                       num_filters: int = 128,
                       kernel_sizes: list = [3, 4, 5],
                       num_classes: int = 3) -> Model:
        """
        CNN + LSTM hybrid model
        """
        # Input
        inputs = Input(shape=(max_len,))
        
        # Embedding
        embedding = Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            input_length=max_len
        )(inputs)
        
        # Multiple CNN filters with different kernel sizes
        conv_blocks = []
        for kernel_size in kernel_sizes:
            conv = Conv1D(
                filters=num_filters,
                kernel_size=kernel_size,
                padding='same',
                activation='relu'
            )(embedding)
            pool = MaxPooling1D(pool_size=2)(conv)
            conv_blocks.append(pool)
        
        # Concatenate CNN outputs
        if len(conv_blocks) > 1:
            cnn_output = Concatenate(axis=-1)(conv_blocks)
        else:
            cnn_output = conv_blocks[0]
        
        # LSTM layer
        lstm = LSTM(lstm_units, return_sequences=False)(cnn_output)
        
        # Dense layers
        dense1 = Dense(64, activation='relu')(lstm)
        dropout1 = Dropout(0.3)(dense1)
        
        # Output
        outputs = Dense(num_classes, activation='softmax')(dropout1)
        
        model = Model(inputs=inputs, outputs=outputs)
        return model
    
    @staticmethod
    def build_transformer(vocab_size: int,
                          max_len: int,
                          embedding_dim: int = 128,
                          num_heads: int = 4,
                          ff_dim: int = 256,
                          num_layers: int = 2,
                          num_classes: int = 3) -> Model:
        """
        Transformer encoder model
        """
        # Input
        inputs = Input(shape=(max_len,))
        
        # Embedding + positional encoding
        embedding = Embedding(vocab_size, embedding_dim)(inputs)
        x = PositionalEncodingLayer(max_len=max_len, embedding_dim=embedding_dim)(embedding)
        
        # Transformer blocks
        for _ in range(num_layers):
            # Multi-head attention
            attn_output = MultiHeadAttention(
                num_heads=num_heads,
                key_dim=embedding_dim // num_heads
            )(x, x)
            attn_output = Dropout(0.1)(attn_output)
            out1 = LayerNormalization(epsilon=1e-6)(x + attn_output)
            
            # Feed forward
            ffn = Dense(ff_dim, activation='relu')(out1)
            ffn = Dense(embedding_dim)(ffn)
            ffn = Dropout(0.1)(ffn)
            x = LayerNormalization(epsilon=1e-6)(out1 + ffn)
        
        # Pooling
        x = GlobalAveragePooling1D()(x)
        x = Dropout(0.3)(x)
        
        # Output
        outputs = Dense(num_classes, activation='softmax')(x)
        
        model = Model(inputs=inputs, outputs=outputs)
        return model
    
    @staticmethod
    def build_ensemble(vocab_size: int,
                       max_len: int,
                       embedding_dim: int = 128,
                       num_classes: int = 3) -> Model:
        """
        Ensemble of multiple architectures
        """
        # Input
        inputs = Input(shape=(max_len,))
        
        # Shared embedding
        embedding = Embedding(vocab_size, embedding_dim)(inputs)
        
        # Branch 1: BiLSTM
        bilstm = Bidirectional(LSTM(64, return_sequences=True))(embedding)
        bilstm = GlobalMaxPooling1D()(bilstm)
        bilstm = Dense(32, activation='relu')(bilstm)
        
        # Branch 2: CNN
        conv = Conv1D(128, 3, activation='relu')(embedding)
        conv = GlobalMaxPooling1D()(conv)
        conv = Dense(32, activation='relu')(conv)
        
        # Branch 3: Attention
        attention = MultiHeadAttention(num_heads=2, key_dim=64)(embedding, embedding)
        attention = GlobalAveragePooling1D()(attention)
        attention = Dense(32, activation='relu')(attention)
        
        # Concatenate all branches
        concatenated = Concatenate()([bilstm, conv, attention])
        
        # Final layers
        x = Dense(128, activation='relu')(concatenated)
        x = Dropout(0.5)(x)
        x = Dense(64, activation='relu')(x)
        x = Dropout(0.3)(x)
        
        # Output
        outputs = Dense(num_classes, activation='softmax')(x)
        
        model = Model(inputs=inputs, outputs=outputs)
        return model