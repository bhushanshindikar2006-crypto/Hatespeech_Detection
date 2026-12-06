"""
Basic visualization utilities using matplotlib
"""

from pathlib import Path
from typing import List, Dict, Optional
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


class Plotter:
    """Create basic visualizations."""

    def __init__(self, style: str = 'default'):
        plt.style.use(style)
        self.colors = {
            'hate': '#ff6b6b',
            'offensive': '#feca57',
            'neutral': '#48dbfb',
            'primary': '#6366f1',
            'success': '#10b981',
            'warning': '#f59e0b',
            'danger': '#ef4444',
        }

    def _save_or_return(self, fig: plt.Figure, save_path: Optional[str]) -> Optional[plt.Figure]:
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
            return None
        return fig

    def plot_pie_chart(self,
                       sentence_results: List[Dict],
                       save_path: Optional[str] = None) -> Optional[plt.Figure]:
        """Plot pie chart of class distribution."""
        if not sentence_results:
            return None

        class_counts = {'Hate': 0, 'Offensive': 0, 'Neutral': 0}
        for result in sentence_results:
            cls = result.get('class', 'Neutral')
            class_counts[cls] = class_counts.get(cls, 0) + 1

        labels = []
        sizes = []
        colors = []

        for class_name, count in class_counts.items():
            if count > 0:
                labels.append(f"{class_name}\n({count})")
                sizes.append(count)
                colors.append(self.colors.get(class_name.lower(), self.colors['primary']))

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.pie(
            sizes,
            labels=labels,
            colors=colors,
            autopct='%1.1f%%',
            startangle=90,
            textprops={'fontsize': 12, 'fontweight': 'bold'},
        )
        ax.set_title('Sentence Classification Distribution', fontsize=16, fontweight='bold', pad=20)
        fig.tight_layout()
        return self._save_or_return(fig, save_path)

    def plot_confidence_bars(self,
                             sentence_results: List[Dict],
                             save_path: Optional[str] = None) -> Optional[plt.Figure]:
        """Plot bar chart of confidence per sentence."""
        if not sentence_results:
            return None

        sentences = [f"S{i + 1}" for i in range(len(sentence_results))]
        confidences = [float(r.get('confidence', 0)) for r in sentence_results]
        classes = [r.get('class', 'Neutral') for r in sentence_results]
        colors = [self.colors.get(c.lower(), self.colors['primary']) for c in classes]

        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.bar(sentences, confidences, color=colors, alpha=0.8)

        ax.set_ylim(0, 1.05)
        ax.set_ylabel('Confidence Score', fontsize=12)
        ax.set_xlabel('Sentences', fontsize=12)
        ax.set_title('Confidence Scores by Sentence', fontsize=16, fontweight='bold', pad=20)
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Threshold')

        for bar, conf in zip(bars, confidences):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.01,
                f'{conf:.2f}',
                ha='center',
                va='bottom',
                fontsize=10,
            )

        legend_elements = [
            Patch(facecolor=self.colors['hate'], label='Hate'),
            Patch(facecolor=self.colors['offensive'], label='Offensive'),
            Patch(facecolor=self.colors['neutral'], label='Neutral'),
        ]
        ax.legend(handles=legend_elements, loc='upper right')
        fig.tight_layout()
        return self._save_or_return(fig, save_path)

    def plot_training_history(self,
                              history,
                              save_path: Optional[str] = None) -> Optional[plt.Figure]:
        """Plot training history."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        hist = history.history

        axes[0, 0].plot(hist.get('accuracy', []), label='Train', linewidth=2)
        axes[0, 0].plot(hist.get('val_accuracy', []), label='Validation', linewidth=2)
        axes[0, 0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].plot(hist.get('loss', []), label='Train', linewidth=2)
        axes[0, 1].plot(hist.get('val_loss', []), label='Validation', linewidth=2)
        axes[0, 1].set_title('Model Loss', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        if 'precision' in hist:
            axes[1, 0].plot(hist['precision'], label='Train', linewidth=2)
            if 'val_precision' in hist:
                axes[1, 0].plot(hist['val_precision'], label='Validation', linewidth=2)
            axes[1, 0].set_title('Model Precision', fontsize=14, fontweight='bold')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Precision')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)

        if 'recall' in hist:
            axes[1, 1].plot(hist['recall'], label='Train', linewidth=2)
            if 'val_recall' in hist:
                axes[1, 1].plot(hist['val_recall'], label='Validation', linewidth=2)
            axes[1, 1].set_title('Model Recall', fontsize=14, fontweight='bold')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Recall')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)

        fig.tight_layout()
        return self._save_or_return(fig, save_path)

    def plot_confusion_matrix(self,
                              cm: np.ndarray,
                              class_names: Optional[List[str]] = None,
                              save_path: Optional[str] = None) -> Optional[plt.Figure]:
        """Plot confusion matrix."""
        if class_names is None:
            class_names = ['Hate', 'Offensive', 'Neutral']
        cm = np.asarray(cm)
        fig, ax = plt.subplots(figsize=(8, 6))

        im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
        fig.colorbar(im, ax=ax)
        ax.set_xticks(np.arange(len(class_names)))
        ax.set_yticks(np.arange(len(class_names)))
        ax.set_xticklabels(class_names)
        ax.set_yticklabels(class_names)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

        thresh = cm.max() / 2 if cm.size else 0
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                ax.text(
                    j, i, cm[i, j],
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                )

        ax.set_title('Confusion Matrix', fontsize=16, fontweight='bold')
        ax.set_ylabel('True Label', fontsize=12)
        ax.set_xlabel('Predicted Label', fontsize=12)
        fig.tight_layout()
        return self._save_or_return(fig, save_path)
