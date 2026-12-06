"""
Project configuration defaults.
"""

import os
from pathlib import Path


class Config:
    BASE_DIR = Path(__file__).parent.parent.parent
    DATASET_PATH = os.getenv('DATASET_PATH', str(BASE_DIR / 'data' / 'raw' / 'labeled_data.csv'))
    TEXT_COLUMN = os.getenv('TEXT_COLUMN', 'tweet')
    LABEL_COLUMN = os.getenv('LABEL_COLUMN', 'class')
