"""
Dataset registry for managing multiple datasets
"""

import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Optional, List
import json

class DatasetRegistry:
    """
    Register and manage different datasets
    """
    
    def __init__(self):
        self.base_dir = Path(__file__).parent.parent.parent / 'data' / 'raw'
        
        # Register datasets
        self.datasets = {
            'davidson': {
                'path': 'labeled_data.csv',
                'text_col': 'tweet',
                'label_col': 'class',
                'description': 'Davidson Hate Speech and Offensive Language Dataset',
                'label_mapping': {0: 0, 1: 1, 2: 2},  # Keep as is
                'source': 'https://github.com/t-davidson/hate-speech-and-offensive-language'
            },
            
            # Add YOUR dataset here
            'my_dataset': {
                'path': 'YOUR_DATASET.csv',  # Change this
                'text_col': 'text',            # Change to your text column
                'label_col': 'label',           # Change to your label column
                'description': 'My custom hate speech dataset',
                'label_mapping': {               # Map your labels to 0,1,2
                    'hate': 0,
                    'offensive': 1,
                    'neutral': 2
                }
            }
        }
    
    def list_datasets(self) -> Dict[str, str]:
        """List all available datasets"""
        return {name: info['description'] for name, info in self.datasets.items()}
    
    def get_dataset_info(self, name: str) -> Optional[Dict]:
        """Get information about a specific dataset"""
        return self.datasets.get(name)
    
    def register_dataset(self, 
                        name: str,
                        path: str,
                        text_col: str,
                        label_col: str,
                        description: str = "",
                        label_mapping: Optional[Dict] = None):
        """Register a new dataset"""
        self.datasets[name] = {
            'path': path,
            'text_col': text_col,
            'label_col': label_col,
            'description': description,
            'label_mapping': label_mapping or {}
        }
        print(f"✅ Dataset '{name}' registered successfully")
    
    def load_dataset(self, name: str = 'davidson') -> Tuple[pd.Series, pd.Series]:
        """
        Load a dataset by name
        
        Args:
            name: Dataset name from registry
            
        Returns:
            Tuple of (texts, labels)
        """
        if name not in self.datasets:
            available = ', '.join(self.datasets.keys())
            raise ValueError(f"Dataset '{name}' not found. Available: {available}")
        
        info = self.datasets[name]
        filepath = self.base_dir / info['path']
        
        if not filepath.exists():
            # Try alternative paths
            alt_path = Path(__file__).parent.parent.parent / 'data' / 'raw' / info['path']
            if alt_path.exists():
                filepath = alt_path
            else:
                raise FileNotFoundError(f"Dataset not found at {filepath} or {alt_path}")
        
        # Load based on file extension
        if filepath.suffix == '.csv':
            df = pd.read_csv(filepath)
        elif filepath.suffix == '.json':
            df = pd.read_json(filepath)
        elif filepath.suffix == '.parquet':
            df = pd.read_parquet(filepath)
        else:
            df = pd.read_csv(filepath)  # Default to CSV
        
        print(f"✅ Loaded {name} dataset from: {filepath}")
        print(f"   Shape: {df.shape}")
        print(f"   Columns: {list(df.columns)}")
        
        # Extract text and labels
        texts = df[info['text_col']]
        labels = df[info['label_col']]
        
        # Apply label mapping if needed
        if info.get('label_mapping'):
            labels = labels.map(info['label_mapping'])
        
        # Remove any rows with NaN
        mask = texts.notna() & labels.notna()
        texts = texts[mask]
        labels = labels[mask]
        
        # Show distribution
        print(f"\n📊 Class distribution:")
        for label, count in labels.value_counts().items():
            print(f"   Class {label}: {count} samples ({count/len(labels)*100:.1f}%)")
        
        return texts, labels
    
    def combine_datasets(self, dataset_names: List[str]) -> Tuple[pd.Series, pd.Series]:
        """
        Combine multiple datasets
        """
        all_texts = []
        all_labels = []
        
        for name in dataset_names:
            print(f"\n🔄 Loading {name}...")
            texts, labels = self.load_dataset(name)
            all_texts.extend(texts)
            all_labels.extend(labels)
        
        print(f"\n✅ Combined dataset: {len(all_texts)} total samples")
        return pd.Series(all_texts), pd.Series(all_labels)
    
    def export_registry(self, path: str):
        """Export registry to JSON"""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.datasets, f, indent=2)
    
    def import_registry(self, path: str):
        """Import registry from JSON"""
        with open(path, 'r', encoding='utf-8') as f:
            self.datasets = json.load(f)

# Create global instance
registry = DatasetRegistry()