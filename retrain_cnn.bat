@echo off
REM Quick Start: Retrain CNN for Soil Type Prediction
REM This script runs the improved CNN training pipeline

setlocal enabledelayedexpansion

cd /d "%~dp0"

echo.
echo ======================================================================
echo    AGRIENSE — SOIL-BASED CROP RECOMMENDATION SYSTEM
echo    CNN RETRAINING WITH EFFICIENTNETB0
echo ======================================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Please install Python 3.8+ first.
    pause
    exit /b 1
)

echo [INFO] Python version:
python --version
echo.

REM Check if required packages are installed
echo [INFO] Checking required packages...
python -c "import tensorflow; print('[OK] TensorFlow')" || (echo [WARNING] TensorFlow not found. Installing... && pip install tensorflow)
python -c "import keras; print('[OK] Keras')" || (echo [WARNING] Keras not found. Installing... && pip install keras)
python -c "import sklearn; print('[OK] scikit-learn')" || (echo [WARNING] scikit-learn not found. Installing... && pip install scikit-learn)
python -c "import matplotlib; print('[OK] Matplotlib')" || (echo [WARNING] Matplotlib not found. Installing... && pip install matplotlib)
python -c "import seaborn; print('[OK] Seaborn')" || (echo [WARNING] Seaborn not found. Installing... && pip install seaborn)
python -c "import cv2; print('[OK] OpenCV')" || (echo [WARNING] OpenCV not found. Installing... && pip install opencv-python)

echo.
echo ======================================================================
echo    STARTING CNN TRAINING
echo ======================================================================
echo.

REM Check if dataset exists
if not exist "data\Dataset\Train\" (
    echo [ERROR] Training dataset not found at: data\Dataset\Train\
    echo [INFO] Please ensure the following structure exists:
    echo.
    echo    data\Dataset\Train\
    echo    ├── Alluvial soil\
    echo    ├── Black Soil\
    echo    ├── Clay soil\
    echo    └── Red soil\
    echo.
    echo    data\Dataset\test\
    echo    ├── Alluvial soil\
    echo    ├── Black Soil\
    echo    ├── Clay soil\
    echo    └── Red soil\
    echo.
    pause
    exit /b 1
)

echo [INFO] Dataset found. Starting training...
echo.

REM Run the training script
python models\train_cnn.py

if %errorlevel% equ 0 (
    echo.
    echo ======================================================================
    echo    [SUCCESS] CNN TRAINING COMPLETED
    echo ======================================================================
    echo.
    echo New model saved at: models\cnn_soil_model.h5
    echo Class names saved at: models\cnn_class_names.json
    echo Evaluation plots saved at: models\cnn_plots\
    echo.
    echo Next steps:
    echo   1. Review the plots in models\cnn_plots\
    echo   2. Run the PyQt app: python pyqt_app\user_mode_glassmorphism.py
    echo   3. Test with soil images to verify predictions
    echo.
) else (
    echo.
    echo ======================================================================
    echo    [ERROR] TRAINING FAILED
    echo ======================================================================
    echo.
    echo Please check the error messages above and:
    echo   1. Ensure all required packages are installed
    echo   2. Verify dataset structure and image formats
    echo   3. Check disk space (at least 2GB recommended)
    echo.
)

pause
exit /b %errorlevel%
