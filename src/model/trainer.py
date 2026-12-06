"""
Advanced training utilities with callbacks and monitoring
"""

import datetime
import json
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc, precision_score, recall_score
)
from sklearn.preprocessing import label_binarize
import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau,
    TensorBoard, CSVLogger, Callback
)


class AdvancedTrainer:
    """
    Advanced training with multiple features
    """

    def __init__(self, model, model_name: str = 'hatespeech_model'):
        self.model = model
        self.model_name = model_name
        self.history = None

        self.log_dir = f"logs/{model_name}_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
        self.checkpoint_dir = "checkpoints"
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)

    def get_callbacks(self, patience: int = 5, monitor: str = 'val_loss'):
        """Get advanced callbacks for training."""
        return [
            EarlyStopping(
                monitor=monitor,
                patience=patience,
                restore_best_weights=True,
                verbose=1,
            ),
            ModelCheckpoint(
                filepath=os.path.join(self.checkpoint_dir, f'{self.model_name}_best.h5'),
                monitor=monitor,
                save_best_only=True,
                save_weights_only=False,
                verbose=1,
            ),
            ReduceLROnPlateau(
                monitor=monitor,
                factor=0.5,
                patience=max(1, patience // 2),
                min_lr=1e-7,
                verbose=1,
            ),
            TensorBoard(
                log_dir=self.log_dir,
                histogram_freq=1,
                write_graph=True,
                update_freq='epoch',
            ),
            CSVLogger(
                filename=os.path.join(self.log_dir, 'training_log.csv'),
                separator=',',
                append=False,
            ),
            MetricsCallback(),
        ]

    def train(self,
              X_train, y_train,
              X_val, y_val,
              epochs: int = 50,
              batch_size: int = 32,
              class_weight: dict = None):
        """Train the model with advanced features."""
        if not self.model.optimizer:
            self.model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                loss='categorical_crossentropy',
                metrics=['accuracy', tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall')],
            )

        callbacks = self.get_callbacks()
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            class_weight=class_weight,
            verbose=1,
            shuffle=True,
        )
        return self.history

    def evaluate(self, X_test, y_test, class_names=None):
        """Comprehensive model evaluation supporting arbitrary compiled metrics."""
        if class_names is None:
            class_names = ['Hate', 'Offensive', 'Neutral']

        y_pred_proba = self.model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)
        y_true = np.argmax(y_test, axis=1)
        labels = list(range(len(class_names)))

        eval_metrics = self.model.evaluate(X_test, y_test, verbose=0, return_dict=True)
        loss = float(eval_metrics.get('loss', 0.0))
        accuracy = float(eval_metrics.get('accuracy', np.mean(y_true == y_pred)))
        precision = float(
            eval_metrics.get(
                'precision',
                precision_score(y_true, y_pred, average='weighted', zero_division=0),
            )
        )
        recall = float(
            eval_metrics.get(
                'recall',
                recall_score(y_true, y_pred, average='weighted', zero_division=0),
            )
        )
        f1_val = 2 * (precision * recall) / (precision + recall + 1e-7)

        cm = confusion_matrix(y_true, y_pred, labels=labels)
        report = classification_report(
            y_true, y_pred, labels=labels, target_names=class_names, output_dict=True, zero_division=0
        )

        y_test_bin = label_binarize(y_true, classes=labels)
        if len(class_names) == 2 and y_test_bin.shape[1] == 1:
            y_test_bin = np.hstack([1 - y_test_bin, y_test_bin])

        roc_auc = {}
        for i in range(len(class_names)):
            if len(np.unique(y_test_bin[:, i])) == 2:
                fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_pred_proba[:, i])
                roc_auc[i] = float(auc(fpr, tpr))
            else:
                roc_auc[i] = None

        return {
            'loss': loss,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': float(f1_val),
            'confusion_matrix': cm.tolist(),
            'classification_report': report,
            'roc_auc': roc_auc,
        }

    def plot_training_history(self, save_path: str = None):
        """Plot training history with advanced styling."""
        if not self.history:
            return

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        hist = self.history.history

        axes[0, 0].plot(hist.get('accuracy', []), label='Train Accuracy', linewidth=2)
        axes[0, 0].plot(hist.get('val_accuracy', []), label='Val Accuracy', linewidth=2)
        axes[0, 0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].plot(hist.get('loss', []), label='Train Loss', linewidth=2)
        axes[0, 1].plot(hist.get('val_loss', []), label='Val Loss', linewidth=2)
        axes[0, 1].set_title('Model Loss', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        if 'precision' in hist:
            axes[1, 0].plot(hist['precision'], label='Train Precision', linewidth=2)
            if 'val_precision' in hist:
                axes[1, 0].plot(hist['val_precision'], label='Val Precision', linewidth=2)
            axes[1, 0].set_title('Model Precision', fontsize=14, fontweight='bold')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Precision')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)

        if 'recall' in hist:
            axes[1, 1].plot(hist['recall'], label='Train Recall', linewidth=2)
            if 'val_recall' in hist:
                axes[1, 1].plot(hist['val_recall'], label='Val Recall', linewidth=2)
            axes[1, 1].set_title('Model Recall', fontsize=14, fontweight='bold')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Recall')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)

        fig.tight_layout()
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
        else:
            plt.show()

    def save_model_with_metadata(self, path: str):
        """Save model along with metadata."""
        os.makedirs(path, exist_ok=True)
        model_path = os.path.join(path, f'{self.model_name}.h5')
        self.model.save(model_path)

        val_acc = self.history.history.get('val_accuracy') if self.history else None
        val_loss = self.history.history.get('val_loss') if self.history else None

        metadata = {
            'model_name': self.model_name,
            'saved_date': datetime.datetime.now().isoformat(),
            'final_accuracy': float(val_acc[-1]) if val_acc else None,
            'final_loss': float(val_loss[-1]) if val_loss else None,
            'architecture': self.model.to_json(),
        }

        metadata_path = os.path.join(path, f'{self.model_name}_metadata.json')
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2)


class MetricsCallback(Callback):
    """Custom callback for additional metrics."""

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        if 'precision' in logs and 'recall' in logs:
            p, r = logs['precision'], logs['recall']
            logs['f1_score'] = 2 * (p * r) / (p + r + 1e-7)
        if 'val_precision' in logs and 'val_recall' in logs:
            vp, vr = logs['val_precision'], logs['val_recall']
            logs['val_f1_score'] = 2 * (vp * vr) / (vp + vr + 1e-7)
