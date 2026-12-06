"""
Tests module initialization
"""

import pytest
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Common test fixtures
@pytest.fixture
def sample_texts():
    """Provide sample texts for testing"""
    return [
        "I love this movie!",
        "This is so stupid and dumb",
        "I hate you and everyone like you",
        "The weather is nice today",
    ]

@pytest.fixture
def sample_predictions():
    """Provide sample predictions for testing"""
    return [
        {'class': 'Neutral', 'confidence': 0.92},
        {'class': 'Offensive', 'confidence': 0.87},
        {'class': 'Hate', 'confidence': 0.95},
        {'class': 'Neutral', 'confidence': 0.89},
    ]

__all__ = ['sample_texts', 'sample_predictions']