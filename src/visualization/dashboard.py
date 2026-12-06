"""
Interactive dashboard for hate speech analysis
"""

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import List, Dict, Any
import json

class InteractiveDashboard:
    """
    Create interactive dashboards using Plotly
    """
    
    @staticmethod
    def create_classification_dashboard(results: Dict[str, Any]) -> go.Figure:
        """
        Create comprehensive classification dashboard
        """
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Class Distribution', 'Confidence Scores',
                          'Sentence Analysis', 'Probability Distribution'),
            specs=[[{'type': 'pie'}, {'type': 'bar'}],
                   [{'type': 'scatter'}, {'type': 'heatmap'}]]
        )
        
        # Pie chart - Class distribution
        if results.get('sentence_results'):
            class_counts = {'Hate': 0, 'Offensive': 0, 'Neutral': 0}
            for sent in results['sentence_results']:
                cls = sent.get('class', 'Neutral')
                class_counts[cls] = class_counts.get(cls, 0) + 1
            
            fig.add_trace(
                go.Pie(
                    labels=list(class_counts.keys()),
                    values=list(class_counts.values()),
                    marker=dict(colors=['#ff6b6b', '#feca57', '#48dbfb']),
                    textinfo='label+percent',
                    hole=0.3
                ),
                row=1, col=1
            )
        
        # Bar chart - Confidence scores
        if results.get('sentence_results'):
            sentences = [f"S{i+1}" for i in range(len(results['sentence_results']))]
            confidences = [s['confidence'] for s in results['sentence_results']]
            classes = [s['class'] for s in results['sentence_results']]
            
            colors = ['#ff6b6b' if c == 'Hate' else '#feca57' if c == 'Offensive' else '#48dbfb' 
                     for c in classes]
            
            fig.add_trace(
                go.Bar(
                    x=sentences,
                    y=confidences,
                    marker_color=colors,
                    text=[f"{c:.2f}" for c in confidences],
                    textposition='outside'
                ),
                row=1, col=2
            )
        
        # Scatter plot - Confidence over sentences
        if results.get('sentence_results'):
            fig.add_trace(
                go.Scatter(
                    x=list(range(1, len(results['sentence_results'])+1)),
                    y=confidences,
                    mode='lines+markers',
                    line=dict(color='#6366f1', width=3),
                    marker=dict(size=10, color=colors),
                    name='Confidence'
                ),
                row=2, col=1
            )
        
        # Heatmap - Probability matrix
        if results.get('sentence_results'):
            probs = []
            for sent in results['sentence_results']:
                if 'probabilities' in sent:
                    probs.append([
                        sent['probabilities'].get('Hate', 0),
                        sent['probabilities'].get('Offensive', 0),
                        sent['probabilities'].get('Neutral', 0)
                    ])
            
            if probs:
                fig.add_trace(
                    go.Heatmap(
                        z=probs,
                        x=['Hate', 'Offensive', 'Neutral'],
                        y=[f"S{i+1}" for i in range(len(probs))],
                        colorscale='Viridis',
                        text=[[f"{p:.2f}" for p in row] for row in probs],
                        texttemplate='%{text}',
                        textfont={"size": 10}
                    ),
                    row=2, col=2
                )
        
        # Update layout
        fig.update_layout(
            title_text="Hate Speech Analysis Dashboard",
            showlegend=False,
            height=800,
            template='plotly_white'
        )
        
        return fig
    
    @staticmethod
    def create_temporal_analysis(timestamps: List[str],
                                classifications: List[str],
                                confidences: List[float]) -> go.Figure:
        """
        Create temporal analysis visualization
        """
        df = pd.DataFrame({
            'timestamp': pd.to_datetime(timestamps),
            'classification': classifications,
            'confidence': confidences
        })
        
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Classification Over Time', 'Confidence Trends'),
            shared_xaxes=True
        )
        
        # Classification over time
        colors = {'Hate': '#ff6b6b', 'Offensive': '#feca57', 'Neutral': '#48dbfb'}
        
        for cls in df['classification'].unique():
            mask = df['classification'] == cls
            fig.add_trace(
                go.Scatter(
                    x=df[mask]['timestamp'],
                    y=[cls] * mask.sum(),
                    mode='markers',
                    marker=dict(color=colors[cls], size=10),
                    name=cls
                ),
                row=1, col=1
            )
        
        # Confidence trend
        fig.add_trace(
            go.Scatter(
                x=df['timestamp'],
                y=df['confidence'],
                mode='lines+markers',
                line=dict(color='#6366f1', width=2),
                marker=dict(size=8),
                name='Confidence'
            ),
            row=2, col=1
        )
        
        fig.update_layout(
            title_text="Temporal Analysis",
            height=600,
            showlegend=True,
            template='plotly_white'
        )
        
        return fig
    
    @staticmethod
    def create_word_importance(words: List[str],
                              importances: List[float],
                              top_n: int = 20) -> go.Figure:
        """
        Create word importance visualization
        """
        # Sort and get top N
        sorted_idx = np.argsort(importances)[::-1][:top_n]
        top_words = [words[i] for i in sorted_idx]
        top_importances = [importances[i] for i in sorted_idx]
        
        fig = go.Figure(data=[
            go.Bar(
                x=top_importances[::-1],
                y=top_words[::-1],
                orientation='h',
                marker=dict(
                    color=top_importances[::-1],
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="Importance")
                ),
                text=[f"{imp:.3f}" for imp in top_importances[::-1]],
                textposition='outside'
            )
        ])
        
        fig.update_layout(
            title="Top Important Words",
            xaxis_title="Importance Score",
            yaxis_title="Words",
            height=600,
            template='plotly_white'
        )
        
        return fig
    
    @staticmethod
    def create_model_comparison(model_names: List[str],
                               metrics: Dict[str, List[float]]) -> go.Figure:
        """
        Create model comparison dashboard
        """
        fig = go.Figure()
        
        metrics_colors = {
            'accuracy': '#6366f1',
            'precision': '#10b981',
            'recall': '#f59e0b',
            'f1': '#ef4444'
        }
        
        for metric_name, values in metrics.items():
            if metric_name in metrics_colors:
                fig.add_trace(go.Bar(
                    name=metric_name.capitalize(),
                    x=model_names,
                    y=values,
                    marker_color=metrics_colors[metric_name],
                    text=[f"{v:.3f}" for v in values],
                    textposition='inside'
                ))
        
        fig.update_layout(
            title="Model Performance Comparison",
            barmode='group',
            xaxis_title="Models",
            yaxis_title="Score",
            yaxis_range=[0, 1],
            height=500,
            template='plotly_white'
        )
        
        return fig

class DashboardExporter:
    """
    Export dashboards to various formats
    """
    
    @staticmethod
    def to_html(fig: go.Figure, filename: str):
        """Export to HTML"""
        fig.write_html(filename)
    
    @staticmethod
    def to_json(fig: go.Figure, filename: str):
        """Export to JSON"""
        with open(filename, 'w') as f:
            f.write(fig.to_json())
    
    @staticmethod
    def to_image(fig: go.Figure, filename: str, format: str = 'png'):
        """Export to image (requires kaleido)"""
        fig.write_image(filename, format=format)