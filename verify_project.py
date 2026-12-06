"""
Verify all project files are present
"""

import os
import sys
from pathlib import Path

def verify_files():
    """Check if all required files exist"""
    
    required_files = [
        'src/preprocessing/__init__.py',
        'src/preprocessing/text_cleaner.py',
        'src/preprocessing/emoji_handler.py',
        'src/preprocessing/data_loader.py',
        'src/preprocessing/preprocess.py',
        'src/preprocessing/advanced_cleaner.py',
        'src/preprocessing/batch_processor.py',
        'src/model/__init__.py',
        'src/model/train.py',
        'src/model/predict.py',
        'src/model/build_model.py',
        'src/model/advanced_model.py',
        'src/model/trainer.py',
        'src/utils/__init__.py',
        'src/utils/config.py',
        'src/utils/dictionary.py',
        'src/utils/logger.py',
        'src/utils/metrics.py',
        'src/utils/severity.py',
        'src/utils/file_handler.py',
        'src/visualization/__init__.py',
        'src/visualization/plotter.py',
        'tests/__init__.py',
        'tests/test_api.py',
        'tests/test_model.py',
        'tests/test_preprocessing.py',
        'app.py',
        'requirements.txt'
    ]
    
    print("=" * 60)
    print("🔍 VERIFYING PROJECT FILES")
    print("=" * 60)
    
    missing_files = []
    
    for file_path in required_files:
        if Path(file_path).exists():
            print(f"✅ {file_path}")
        else:
            print(f"❌ {file_path} (MISSING)")
            missing_files.append(file_path)
    
    print("\n" + "=" * 60)
    if missing_files:
        print(f"⚠️ Missing {len(missing_files)} files:")
        for f in missing_files:
            print(f"   - {f}")
    else:
        print("✅ All required files present!")
    print("=" * 60)
    
    return missing_files

if __name__ == "__main__":
    missing = verify_files()
    if missing:
        print("\n📝 Please create the missing files first.")
        sys.exit(1)
    else:
        print("\n🎉 Project is ready! Run: python -m pytest tests/ -v")