#!/usr/bin/env python3
"""
Quick Start: Retrain CNN for Soil Type Prediction
Run: python retrain_cnn.py
"""

import subprocess
import sys
from pathlib import Path

def check_package(package_name, import_name=None):
    """Check if a package is installed"""
    if import_name is None:
        import_name = package_name
    
    try:
        __import__(import_name)
        print(f"[OK] {package_name}")
        return True
    except ImportError:
        print(f"[WARNING] {package_name} not found. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])
        return True

def main():
    print("\n" + "="*70)
    print("  AGRIENSE — SOIL-BASED CROP RECOMMENDATION SYSTEM")
    print("  CNN RETRAINING WITH EFFICIENTNETB0")
    print("="*70 + "\n")
    
    # Check Python version
    print(f"[INFO] Python version: {sys.version.split()[0]}")
    if sys.version_info < (3, 8):
        print("[ERROR] Python 3.8+ required")
        sys.exit(1)
    
    # Check required packages
    print("\n[INFO] Checking required packages...")
    packages = [
        ("tensorflow", "tensorflow"),
        ("keras", "keras"),
        ("scikit-learn", "sklearn"),
        ("matplotlib", "matplotlib"),
        ("seaborn", "seaborn"),
        ("opencv-python", "cv2"),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
    ]
    
    for pkg, import_name in packages:
        check_package(pkg, import_name)
    
    print("\n" + "="*70)
    print("  CHECKING DATASET")
    print("="*70 + "\n")
    
    # Check dataset structure
    train_dir = Path("data/Dataset/Train")
    test_dir = Path("data/Dataset/test")
    
    if not train_dir.exists():
        print(f"[ERROR] Training dataset not found at: {train_dir}")
        print("\n[INFO] Expected structure:")
        print("""
    data/Dataset/Train/
    ├── Alluvial soil/
    ├── Black Soil/
    ├── Clay soil/
    └── Red soil/

    data/Dataset/test/
    ├── Alluvial soil/
    ├── Black Soil/
    ├── Clay soil/
    └── Red soil/
        """)
        sys.exit(1)
    
    if not test_dir.exists():
        print(f"[ERROR] Test dataset not found at: {test_dir}")
        sys.exit(1)
    
    # Count images in each class
    print("[INFO] Dataset structure verified:")
    for data_dir in [train_dir, test_dir]:
        print(f"\n  {data_dir}:")
        for class_dir in sorted(data_dir.iterdir()):
            if class_dir.is_dir():
                image_count = len(list(class_dir.glob("*.*")))
                print(f"    - {class_dir.name}: {image_count} images")
    
    print("\n" + "="*70)
    print("  STARTING CNN TRAINING")
    print("="*70 + "\n")
    
    # Run training
    try:
        result = subprocess.run([sys.executable, "models/train_cnn.py"], check=False)
        
        if result.returncode == 0:
            print("\n" + "="*70)
            print("  [SUCCESS] CNN TRAINING COMPLETED")
            print("="*70)
            print("\nNew model saved at: models/cnn_soil_model.h5")
            print("Class names saved at: models/cnn_class_names.json")
            print("Evaluation plots saved at: models/cnn_plots/")
            print("\nNext steps:")
            print("  1. Review the plots in models/cnn_plots/")
            print("  2. Run the PyQt app: python pyqt_app/user_mode_glassmorphism.py")
            print("  3. Test with soil images to verify predictions")
            print("\n")
        else:
            print("\n" + "="*70)
            print("  [ERROR] TRAINING FAILED")
            print("="*70)
            print("\nPlease check the error messages above and:")
            print("  1. Ensure all required packages are installed")
            print("  2. Verify dataset structure and image formats")
            print("  3. Check disk space (at least 2GB recommended)")
            print("  4. Try reducing BATCH_SIZE in models/train_cnn.py if out of memory")
            print("\n")
            sys.exit(1)
    
    except Exception as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
