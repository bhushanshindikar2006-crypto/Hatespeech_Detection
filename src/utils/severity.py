"""
Severity calculation module for hate speech detection
"""

from typing import List, Dict, Any, Optional


class SeverityCalculator:
    """
    Calculate severity level based on predictions
    """

    def __init__(self):
        self.severity_levels = ['Low', 'Medium', 'High']
        self.thresholds = {
            'hate_confidence': 0.8,
            'offensive_confidence': 0.7,
            'hate_count': 1,
            'offensive_count': 3,
            'emoji_boost': 0.1,
        }

    def calculate_severity(self,
                           sentence_results: List[Dict],
                           hate_emojis: Optional[List[str]] = None) -> str:
        """Calculate overall severity based on sentence predictions and hate emojis."""
        if not sentence_results:
            return "Medium" if hate_emojis else "Low"

        hate_confidences = [
            float(r.get('confidence', 0))
            for r in sentence_results
            if r.get('class') == 'Hate'
        ]
        offensive_confidences = [
            float(r.get('confidence', 0))
            for r in sentence_results
            if r.get('class') == 'Offensive'
        ]

        hate_count = len(hate_confidences)
        offensive_count = len(offensive_confidences)

        max_hate_conf = max(hate_confidences) if hate_confidences else 0.0
        max_offensive_conf = max(offensive_confidences) if offensive_confidences else 0.0

        emoji_boost = self.thresholds['emoji_boost'] if hate_emojis else 0.0
        effective_hate_conf = max_hate_conf + (emoji_boost if max_hate_conf > 0 else 0.0)
        effective_offensive_conf = max_offensive_conf + (emoji_boost if max_offensive_conf > 0 else 0.0)

        if (
            hate_count >= self.thresholds['hate_count']
            and (effective_hate_conf >= self.thresholds['hate_confidence'] or hate_count >= 2)
        ):
            return "High"
        if (
            hate_count >= 1
            or offensive_count >= self.thresholds['offensive_count']
            or effective_offensive_conf >= self.thresholds['offensive_confidence']
            or (hate_emojis and offensive_count >= 1)
        ):
            return "Medium"
        return "Low"

    def get_severity_score(self,
                           sentence_results: List[Dict],
                           hate_emojis: Optional[List[str]] = None) -> float:
        """Get numerical severity score (0-1)."""
        severity = self.calculate_severity(sentence_results, hate_emojis)
        scores = {'Low': 0.3, 'Medium': 0.6, 'High': 0.9}
        return scores.get(severity, 0.3)

    def get_severity_color(self, severity: str) -> str:
        """Get color code for severity level."""
        colors = {
            'Low': '#48dbfb',
            'Medium': '#feca57',
            'High': '#ff6b6b',
        }
        return colors.get(severity, '#48dbfb')

    def get_recommendation(self, severity: str) -> str:
        """Get cleaning recommendation based on severity."""
        recommendations = {
            'Low': 'No action needed. Content appears safe.',
            'Medium': 'Consider using Medium or Strict cleaning mode.',
            'High': 'Strongly recommend using Strict cleaning mode.',
        }
        return recommendations.get(severity, 'Use standard cleaning.')

    def analyze_risk_factors(self,
                             sentence_results: List[Dict],
                             hate_emojis: Optional[List[str]] = None) -> Dict[str, Any]:
        """Analyze risk factors contributing to severity."""
        hate_count = sum(1 for r in sentence_results if r.get('class') == 'Hate')
        offensive_count = sum(1 for r in sentence_results if r.get('class') == 'Offensive')
        high_conf_hate = sum(
            1 for r in sentence_results
            if r.get('class') == 'Hate' and float(r.get('confidence', 0)) >= self.thresholds['hate_confidence']
        )

        return {
            'hate_speech': hate_count > 0,
            'offensive_language': offensive_count > 0,
            'high_confidence_threats': high_conf_hate > 0,
            'multiple_offenses': (hate_count + offensive_count) > 2,
            'emoji_threats': bool(hate_emojis),
        }


# Create default instance
severity_calculator = SeverityCalculator()
