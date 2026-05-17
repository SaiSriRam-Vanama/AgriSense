# AgriSense -- Soil-Based Crop Recommendation System

A hybrid system integrating deep learning (CNN) for soil classification with region-aware nutrient datasets and machine learning (CatBoost) for crop recommendation. Features both a PyQt5 desktop application and a Streamlit web dashboard.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Datasets](#datasets)
- [Machine Learning Models](#machine-learning-models)
- [System Workflow](#system-workflow)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
  - [PyQt5 Desktop App](#pyqt5-desktop-app)
  - [Streamlit Faculty Dashboard](#streamlit-faculty-dashboard)
- [Performance](#performance)
  - [CNN Soil Classification](#cnn-soil-classification)
  - [Crop Recommendation ML](#crop-recommendation-ml)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [License](#license)
- [Author](#author)

---

## Overview

AgriSense solves the problem of connecting visual soil identification with regional soil chemistry for accurate crop choices. Instead of attempting direct nutrient estimation from images (a notoriously difficult task), the system uses a two-step approach:

1. A Convolutional Neural Network (EfficientNetB0) identifies soil type from a smartphone-captured image.
2. The predicted soil type serves as an index to retrieve real chemical soil data from region-specific validated datasets.

A region decision module routes queries to either the Gujarat Lab Dataset (direct nearest-neighbor lookup) or the general Kaggle dataset (CatBoost model prediction).

**Key technologies:** Python, PyQt5, TensorFlow/Keras, Scikit-Learn, CatBoost, XGBoost, LightGBM, Streamlit, Pandas, NumPy, Matplotlib, Seaborn.

---

## Architecture

```
Upload Image
     |
     v
CNN (EfficientNetB0) --> Soil Type (Alluvial, Black, Clay, Red)
     |
     v
Select Region
     |
     +---> Gujarat --> Gujarat Lab Dataset --> Nearest-Neighbor Lookup --> Crop
     |
     +---> Others  --> General Dataset + CatBoost ML Model --> Crop
```

The CNN model uses transfer learning with an EfficientNetB0 backbone pre-trained on ImageNet. The base model is frozen, and a custom classification head is added:

- Global Average Pooling
- Dense(256, ReLU) + BatchNorm + Dropout(0.3)
- Dense(128, ReLU) + BatchNorm + Dropout(0.2)
- Dense(4, Softmax)

**Input size:** 224 x 224 x 3 | **Total parameters:** 4,412,455

For the Gujarat region, the system performs a nearest-neighbor search in feature space (N, P, K, pH, Temperature, Humidity, Rainfall) against the Gujarat Lab Dataset and returns the matching Crop_Type. For other regions, the soil metrics are fed into a CatBoost classifier trained on 2,200 samples across 22 crop classes.

---

## Datasets

### A. Soil Image Dataset
- **Source:** Kaggle / public soil image datasets
- **Total images:** 1,553 (Train: 1,214, Test: 339)
- **Classes:** Alluvial soil, Black Soil, Clay soil, Red soil
- **Image format:** JPG/JPEG/PNG (mixed resolutions)
- **Augmentation:** Rotation, width/height shift, shear, zoom, flip, brightness adjustment

| Class         | Train | Test | Total |
|---------------|-------|------|-------|
| Alluvial soil | 525   | 53   | 578   |
| Black Soil    | 228   | 116  | 344   |
| Clay soil     | 199   | 65   | 264   |
| Red soil      | 262   | 105  | 367   |

### B. Gujarat Lab Dataset
- **Format:** Excel (`data/DATA_SET_WITH_CROP_TYPE.xlsx`)
- **Samples:** 120 rows
- **Features:** N, P, K, pH, Temperature, Humidity, Rainfall, Crop_Type
- **Usage:** Direct crop lookup for Gujarat region via nearest-neighbor

### C. Crop Recommendation Dataset (Kaggle)
- **Format:** CSV (`data/Crop_recommendation.csv`)
- **Samples:** 2,200
- **Features:** N, P, K, temperature, humidity, ph, rainfall, label
- **Crop classes:** 22 (apple, banana, blackgram, chickpea, coconut, coffee, cotton, grapes, jute, kidneybeans, lentil, maize, mango, mothbeans, mungbean, muskmelon, orange, papaya, pigeonpeas, pomegranate, rice, watermelon)
- **Usage:** ML model training and prediction for non-Gujarat regions

---

## Machine Learning Models

### CNN for Soil Classification
- **Architecture:** EfficientNetB0 (transfer learning)
- **Framework:** TensorFlow/Keras
- **Optimizer:** Adam (lr=0.001)
- **Loss:** Categorical Crossentropy
- **Batch size:** 32
- **Early stopping:** Patience 5
- **LR reduction:** Factor 0.5, patience 2

### Crop Recommendation Models (5 algorithms)
- Logistic Regression
- Random Forest (200 estimators)
- XGBoost (300 estimators, max_depth=6)
- LightGBM (300 estimators)
- CatBoost (300 iterations, depth=6) -- **best performing**

All models evaluated with 80/20 stratified train-test split across both datasets.

---

## System Workflow

1. **Upload soil image** via the PyQt5 desktop app.
2. **CNN predicts soil type** (Alluvial, Black, Clay, or Red soil).
3. **Select region** from dropdown (Gujarat or Others).
4. **Soil metrics auto-generate** from the appropriate dataset (Gujarat Lab or general Kaggle).
5. **Predict crop** -- nearest-neighbor for Gujarat, CatBoost ML for other regions.
6. **View recommendation** displayed in the UI.

### Crop Recommendation Paths

**Gujarat:**
```
Soil Metrics --> Nearest-Neighbor Search in Gujarat Dataset --> Return Crop_Type
```

**Other Regions:**
```
Soil Metrics --> CatBoost ML Model --> Predict Crop Name
```

---

## Project Structure

```
AgriSense/
|
+-- models/
|   +-- train_cnn.py                  CNN training script (EfficientNetB0)
|   +-- train_cnn_improved.py         Improved variant
|   +-- train_ml.py                   Original ML training
|   +-- train_all_models.py           Unified training for both datasets
|   +-- train_all_models_enhanced.py  Enhanced training with advanced plots
|   +-- train_gujarat_ml.py           Gujarat-only ML training
|   +-- cnn_soil_model.h5             Trained CNN model
|   +-- cnn_class_names.json          Class name mappings
|   +-- catboost_crop_model.pkl       Trained CatBoost model
|   +-- cnn_plots/                    Training history and confusion matrix
|   +-- crop_ml_plots/                Crop ML visualization plots
|   +-- gujarat_ml_plots/             Gujarat ML visualization plots
|
+-- data/
|   +-- DATA_SET_WITH_CROP_TYPE.xlsx  Gujarat lab dataset
|   +-- Crop_recommendation.csv       Kaggle all-India dataset
|   +-- Dataset/
|       +-- Train/                    Soil images by class
|       +-- test/                     Soil images by class
|
+-- pyqt_app/
|   +-- app_modern.py                 PyQt5 desktop application (entry point)
|
+-- streamlit_app/
|   +-- faculty_mode.py               Streamlit faculty analytics dashboard
|
+-- utils/
|   +-- preprocessing.py              Data loading and preprocessing
|   +-- metrics_loader.py             Visualization and metrics utilities
|   +-- advanced_metrics.py           Advanced plotting functions
|
+-- tools/
|   +-- test_crop_reco.py             Crop recommendation test script
|   +-- generate_background_concept.py Background image generator
|   +-- plot_gujarat_kaggle_regression_scatter.py
|   +-- generate_gujarat_train_test_graph.py
|
+-- create_gujarat_sample.py          Synthetic Gujarat data generator
+-- retrain_cnn.py                    CNN retraining launcher
+-- retrain_cnn.bat                   Windows batch retraining script
+-- validate_cnn.py                   CNN model validation script
+-- test_metrics.py                   Metrics variation test
+-- requirements.txt                  Python dependencies
+-- soil.newAI.txt                    Research paper text
```

---

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/SaiSriRam-Vanama/AgriSense.git
cd AgriSense

# 2. (Recommended) Create a virtual environment
python -m venv .venv
.venv\Scripts\Activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# 3. Install dependencies
pip install -r requirements.txt

# 4. Ensure datasets are in place
# data/DATA_SET_WITH_CROP_TYPE.xlsx
# data/Crop_recommendation.csv
# data/Dataset/Train/ (soil images by class)
# data/Dataset/test/  (soil images by class)
```

---

## Usage

The system has two distinct interfaces: **User Mode** (PyQt5 desktop app) for end-users to get crop recommendations from soil images, and **Faculty Mode** (Streamlit web dashboard) for researchers/analysts to explore models and data.

---

### User Mode (PyQt5 Desktop App)

```bash
python pyqt_app/app_modern.py
```

This is the primary end-user interface. **What it shows:**

- **Soil image upload** -- browse and select a soil photo from your device.
- **CNN soil classification result** -- predicted soil type (Alluvial / Black / Clay / Red) with confidence.
- **Region selection** -- dropdown to choose Gujarat or Others.
- **Soil metrics panel** -- auto-populated N, P, K, pH, Temperature, Humidity, Rainfall values based on the selected region and predicted soil type.
- **Crop recommendation** -- the final predicted crop name displayed prominently.
- **Modern glassmorphism UI** -- styled with cards, gradients, and a dark theme.

Workflow:
1. Upload a soil image using the Browse button.
2. Click "Detect Soil Type" -- CNN classifies the image.
3. Select a region from the dropdown (Gujarat or Others).
4. Click "Generate Metrics" -- soil parameters auto-populate.
5. Click "Predict Best Crop" -- view recommendation.

---

### Faculty Mode (Streamlit Dashboard)

```bash
streamlit run streamlit_app/faculty_mode.py
```

This is an analytics dashboard for faculty, researchers, and data analysts. **What it shows:**

1. **Dataset Overview** -- summary statistics, row counts, column previews, and interactive tables for all 3 datasets (soil images, Gujarat lab data, Kaggle crop data).
2. **CNN Soil Classification** -- model architecture summary, training/validation accuracy and loss curves, confusion matrix, and per-class classification report.
3. **Gujarat Soil Analytics** -- statistical summaries of Gujarat lab data, ML model performance on the Gujarat subset, and advanced visualizations (pair plots, correlation heatmaps, feature distributions).
4. **Crop Recommendation ML** -- per-algorithm performance metrics (Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost) with accuracy bar charts, confusion matrices, and classification reports.
5. **Model Comparison** -- side-by-side accuracy, precision, recall, and F1-score comparisons across all 5 algorithms and both datasets.
6. **Feature Importance Analysis** -- bar charts and SHAP-style summaries showing which soil parameters most influence predictions.
7. **Summary & Insights** -- consolidated key findings, best-performing models, and actionable takeaways.
8. **Research Paper Tables** -- publication-ready formatted tables for inclusion in academic papers.

Each page includes interactive tabs, download buttons for high-resolution graphs, and dynamic model selection dropdowns.

---

## Performance

### CNN Soil Classification

| Metric | Value |
|--------|-------|
| Test Accuracy | 34.51% |
| Architecture | EfficientNetB0 |
| Training Samples | 1,214 |
| Test Samples | 339 |
| Epochs Completed | 13 (early stopped) |

Per-class performance:

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Alluvial soil | 0.14 | 0.32 | 0.19 | 53 |
| Black Soil | 0.09 | 0.01 | 0.02 | 116 |
| Clay soil | 0.00 | 0.00 | 0.00 | 65 |
| Red soil | 0.49 | 0.94 | 0.64 | 105 |

Red soil performs best (94% recall) due to its distinctive visual signature (iron oxide). Black Soil and Clay Soil exhibit high visual overlap, leading to poor discrimination.

### Crop Recommendation ML

Best model across both datasets:

| Dataset | Best Model | Accuracy | Precision | Recall | F1-Score |
|---------|------------|----------|-----------|--------|----------|
| Crop (All-India) | CatBoost | 99.77% | 99.78% | 99.77% | 99.77% |
| Gujarat | CatBoost | 99.77% | 99.78% | 99.77% | 99.77% |

---

## Limitations

- CNN accuracy (34.51%) depends on image quality and is limited to 4 soil classes.
- Black Soil and Clay soil are frequently misclassified due to visual similarity.
- The Gujarat Lab Dataset is region-specific (120 samples) and may not generalize.
- ML performance may vary with data drift.
- No Grad-CAM or explainability visualizations are currently implemented.

---

## Future Work

- Expand soil image dataset to 5,000+ images across 8-10 classes.
- Experiment with advanced architectures (EfficientNetB3, ResNet50, Vision Transformers).
- Add uncertainty quantification (Monte Carlo dropout, test-time augmentation).
- Integrate multimodal data (spectral, weather, satellite imagery).
- Develop mobile applications (Android/iOS) with on-device inference.
- Add fertilizer recommendations, irrigation planning, and pest/disease prediction.
- Implement IoT sensor integration for real-time monitoring.

---

## License

MIT License

Copyright (c) 2026 Sai Sri Ram Vanama

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

---

## Author

**Sai Sri Ram Vanama**

- GitHub: [SaiSriRam-Vanama](https://github.com/SaiSriRam-Vanama)
- LinkedIn: [saisriramv](https://linkedin.com/in/saisriramv)
