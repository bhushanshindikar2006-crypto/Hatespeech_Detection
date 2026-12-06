"""
Advanced metrics calculation and tracking
"""

from datetime import datetime
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, auc,
    average_precision_score, precision_recall_curve, roc_curve
)
from sklearn.preprocessing import label_binarize

try:
    import seaborn as sns
except ImportError:
    sns = None


class MetricsTracker:
    """
    Track and compute various metrics for model evaluation
    """

    def __init__(self):
        self.metrics_history: List[Dict[str, Any]] = []

    def compute_metrics(self,
                        y_true: np.ndarray,
                        y_pred: np.ndarray,
                        y_pred_proba: Optional[np.ndarray] = None,
                        class_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """Compute comprehensive classification metrics."""
        if class_names is None:
            class_names = ['Hate', 'Offensive', 'Neutral']

        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        labels = list(range(len(class_names)))

        metrics: Dict[str, Any] = {
            'timestamp': datetime.now().isoformat(),
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'precision_macro': float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
            'recall_macro': float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
            'f1_macro': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
            'precision_weighted': float(precision_score(y_true, y_pred, average='weighted', zero_division=0)),
            'recall_weighted': float(recall_score(y_true, y_pred, average='weighted', zero_division=0)),
            'f1_weighted': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
            'confusion_matrix': confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        }

        per_class = {}
        for i, class_name in enumerate(class_names):
            y_true_binary = (y_true == i).astype(int)
            y_pred_binary = (y_pred == i).astype(int)

            class_stats: Dict[str, Any] = {
                'precision': float(precision_score(y_true_binary, y_pred_binary, zero_division=0)),
                'recall': float(recall_score(y_true_binary, y_pred_binary, zero_division=0)),
                'f1': float(f1_score(y_true_binary, y_pred_binary, zero_division=0)),
                'support': int(np.sum(y_true_binary)),
            }

            if y_pred_proba is not None and len(np.unique(y_true_binary)) == 2:
                class_stats['roc_auc'] = float(
                    roc_auc_score(y_true_binary, y_pred_proba[:, i])
                )

            per_class[class_name] = class_stats

        metrics['per_class'] = per_class
        self.metrics_history.append(metrics)
        return metrics

    def plot_confusion_matrix(self,
                              cm: np.ndarray,
                              class_names: List[str],
                              save_path: Optional[str] = None) -> None:
        """Plot confusion matrix with styling."""
        fig, ax = plt.subplots(figsize=(10, 8))
        cm = np.asarray(cm)

        if sns is not None:
            sns.heatmap(
                cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=ax
            )
        else:
            im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
            fig.colorbar(im, ax=ax)
            ax.set_xticks(np.arange(len(class_names)))
            ax.set_yticks(np.arange(len(class_names)))
            ax.set_xticklabels(class_names)
            ax.set_yticklabels(class_names)
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, str(cm[i, j]), ha='center', va='center')

        ax.set_title('Confusion Matrix', fontsize=16, fontweight='bold')
        ax.set_ylabel('True Label', fontsize=12)
        ax.set_xlabel('Predicted Label', fontsize=12)

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
        else:
            plt.show()

    def _binarize_labels(self, y_true: np.ndarray, num_classes: int) -> np.ndarray:
        """One-hot encode labels reliably for both binary and multi-class cases."""
        y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))
        if num_classes == 2 and y_true_bin.shape[1] == 1:
            y_true_bin = np.hstack([1 - y_true_bin, y_true_bin])
        return y_true_bin

    def plot_roc_curves(self,
                        y_true: np.ndarray,
                        y_pred_proba: np.ndarray,
                        class_names: List[str],
                        save_path: Optional[str] = None) -> None:
        """Plot ROC curves for each class."""
        fig, ax = plt.subplots(figsize=(10, 8))
        y_true_bin = self._binarize_labels(np.asarray(y_true), len(class_names))
        colors = ['#ff6b6b', '#feca57', '#48dbfb', '#10b981', '#6366f1']

        for i, class_name in enumerate(class_names):
            if len(np.unique(y_true_bin[:, i])) < 2:
                continue
            fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
            roc_auc = auc(fpr, tpr)
            ax.plot(
                fpr, tpr, color=colors[i % len(colors)], lw=2,
                label=f'{class_name} (AUC = {roc_auc:.2f})'
            )

        ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curves', fontsize=16, fontweight='bold')
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
        else:
            plt.show()

    def plot_precision_recall_curves(self,
                                     y_true: np.ndarray,
                                     y_pred_proba: np.ndarray,
                                     class_names: List[str],
                                     save_path: Optional[str] = None) -> None:
        """Plot precision-recall curves."""
        fig, ax = plt.subplots(figsize=(10, 8))
        y_true_bin = self._binarize_labels(np.asarray(y_true), len(class_names))
        colors = ['#ff6b6b', '#feca57', '#48dbfb', '#10b981', '#6366f1']

        for i, class_name in enumerate(class_names):
            if np.sum(y_true_bin[:, i]) == 0:
                continue
            precision, recall, _ = precision_recall_curve(
                y_true_bin[:, i], y_pred_proba[:, i]
            )
            avg_precision = average_precision_score(y_true_bin[:, i], y_pred_proba[:, i])
            ax.plot(
                recall, precision, color=colors[i % len(colors)], lw=2,
                label=f'{class_name} (AP = {avg_precision:.2f})'
            )

        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title('Precision-Recall Curves', fontsize=16, fontweight='bold')
        ax.legend(loc="lower left")
        ax.grid(True, alpha=0.3)

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
        else:
            plt.show()

    def save_metrics(self, path: str) -> None:
        """Save metrics history to file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({
                'metrics_history': self.metrics_history,
                'summary': self.get_summary_stats(),
            }, f, indent=2)

    def get_summary_stats(self) -> Dict[str, Any]:
        """Get summary statistics of all metrics."""
        if not self.metrics_history:
            return {}

        summary = {}
        metrics_keys = ['accuracy', 'f1_macro', 'precision_macro', 'recall_macro']

        for key in metrics_keys:
            values = [m[key] for m in self.metrics_history if key in m]
            if values:
                summary[key] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                    'last': float(values[-1]),
                }

        return summary
