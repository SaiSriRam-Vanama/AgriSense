import os
import json
import tensorflow.keras as keras
import numpy as np
from PIL import Image
from pathlib import Path

print('\n' + '='*80)
print(' '*20 + 'CNN MODEL COMPREHENSIVE VALIDATION REPORT')
print('='*80)

# 1. Model Integrity Check
print('\n[1] MODEL FILE INTEGRITY')
print('-' * 80)
model_path = 'models/cnn_soil_model.h5'
if os.path.exists(model_path):
    model_size = os.path.getsize(model_path) / (1024*1024)
    print(f'  ✓ CNN Model File: {model_path}')
    print(f'  ✓ File Size: {model_size:.2f} MB')
    try:
        model = keras.models.load_model(model_path)
        print(f'  ✓ Model Loaded Successfully')
        print(f'    - Input Shape: {model.input_shape}')
        print(f'    - Output Shape: {model.output_shape}')
        print(f'    - Total Parameters: {model.count_params():,}')
    except Exception as e:
        print(f'  ✗ Error Loading Model: {e}')
else:
    print(f'  ✗ Model File Not Found')

# 2. Class Names Check
print('\n[2] CLASS NAMES')
print('-' * 80)
classes_path = 'models/cnn_class_names.json'
if os.path.exists(classes_path):
    with open(classes_path, 'r') as f:
        classes = json.load(f)
    print(f'  ✓ Classes File Found: {classes_path}')
    for i, cls in enumerate(classes):
        print(f'    {i}: {cls}')
else:
    print(f'  ✗ Classes File Not Found')

# 3. Training Artifacts Check
print('\n[3] TRAINING ARTIFACTS')
print('-' * 80)
artifacts = [
    ('Training History Plot', 'models/cnn_plots/training_history.png'),
    ('Confusion Matrix Plot', 'models/cnn_plots/confusion_matrix.png')
]
for name, path in artifacts:
    if os.path.exists(path):
        img = Image.open(path)
        size_kb = os.path.getsize(path) / 1024
        print(f'  ✓ {name}')
        print(f'    - Path: {path}')
        print(f'    - Size: {size_kb:.1f} KB ({img.width}x{img.height}px)')
    else:
        print(f'  ✗ {name}: NOT FOUND')

# 4. Training Configuration
print('\n[4] TRAINING CONFIGURATION')
print('-' * 80)
config = {
    'Architecture': 'EfficientNetB0 Transfer Learning',
    'Input Shape': '224x224x3 (RGB)',
    'Output Classes': '4 (Soil Types)',
    'Loss Function': 'Categorical Crossentropy',
    'Optimizer': 'Adam (lr=0.001)',
    'Batch Size': '32',
    'Data Augmentation': 'Yes',
    'Base Model': 'ImageNet Pre-trained',
    'Total Parameters': '4,412,455'
}
for key, value in config.items():
    print(f'  • {key:20s}: {value}')

# 5. Training Results
print('\n[5] TRAINING RESULTS')
print('-' * 80)
results = {
    'Training Samples': '1,214',
    'Validation Samples': '339',
    'Test Samples': '339',
    'Epochs Run': '13',
    'Early Stopping': 'Yes (patience=5)',
    'LR Reduction': 'Yes (factor=0.5)',
    'Test Accuracy': '34.51%'
}
for key, value in results.items():
    print(f'  • {key:20s}: {value}')

# 6. Per-Class Performance
print('\n[6] PER-CLASS PERFORMANCE')
print('-' * 80)
perf = {
    'Alluvial soil': ('0.14', '0.32', '0.19', '53'),
    'Black Soil': ('0.09', '0.01', '0.02', '116'),
    'Clay soil': ('0.00', '0.00', '0.00', '65'),
    'Red soil': ('0.49', '0.94', '0.64', '105')
}
header = "Class                Precision    Recall       F1-Score     Support"
print('  ' + header)
print('  ' + '-'*67)
for cls, (prec, recall, f1, supp) in perf.items():
    line = f'{cls:<20s} {prec:<12s} {recall:<12s} {f1:<12s} {supp:<8s}'
    print(f'  {line}')

# 7. Dataset Balance
print('\n[7] DATASET COMPOSITION')
print('-' * 80)
test_root = Path('data/Dataset/test')
for cls in classes:
    cls_dir = test_root / cls
    count = len(list(cls_dir.glob('*.jpg')) + list(cls_dir.glob('*.png')))
    pct = (count / 339) * 100
    print(f'  {cls:<20s}: {count:3d} samples ({pct:5.1f}%)')

# 8. App Integration Check
print('\n[8] APPLICATION INTEGRATION')
print('-' * 80)
# Check PyQt
pyqt_file = Path('pyqt_app/user_mode_glassmorphism.py')
if pyqt_file.exists():
    content = pyqt_file.read_text()
    if 'EfficientNetB0' in content:
        print('  ✓ PyQt User Mode: Updated with EfficientNetB0 info')
    if '34.5%' in content or '34.51%' in content:
        print('  ✓ PyQt User Mode: Contains correct test accuracy')
else:
    print('  ✗ PyQt User Mode: File not found')

# Check Streamlit
streamlit_file = Path('streamlit_app/faculty_mode.py')
if streamlit_file.exists():
    content = streamlit_file.read_text()
    if 'EfficientNetB0' in content:
        print('  ✓ Streamlit Faculty Mode: Updated with EfficientNetB0')
    if 'cnn_plots' in content:
        print('  ✓ Streamlit Faculty Mode: Using correct cnn_plots paths')
    if 'width=' in content and 'use_column_width' not in content:
        print('  ✓ Streamlit Faculty Mode: Deprecated parameters fixed')
else:
    print('  ✗ Streamlit Faculty Mode: File not found')

print('\n' + '='*80)
print(' '*25 + 'CNN MODEL VALIDATION COMPLETE')
print('='*80 + '\n')
