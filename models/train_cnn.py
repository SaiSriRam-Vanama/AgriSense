"""
Improved CNN Training for Soil Type Prediction
Uses EfficientNetB0 with proper input configuration
Compatible with modern TensorFlow/Keras versions
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

# TensorFlow/Keras imports (explicit tf.keras to avoid import edge cases)
import tensorflow as tf
try:
    import tensorflow.keras as keras
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import EfficientNetB0
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
except Exception as e:
    raise ImportError(
        "tf.keras is not available. Ensure TensorFlow 2.15.x is installed in the active venv."
    ) from e

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns


# ============================================================================
# CONFIGURATION
# ============================================================================

DATA_DIR = Path("data/Dataset")
TRAIN_DIR = DATA_DIR / "Train"
TEST_DIR = DATA_DIR / "test"
MODEL_OUT = Path("models/cnn_soil_model.h5")
PLOTS_DIR = Path("models/cnn_plots")

# Image parameters
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
EPOCHS = 50

# Create plots directory
PLOTS_DIR.mkdir(exist_ok=True, parents=True)

# ============================================================================
# DATA LOADING WITH AUGMENTATION
# ============================================================================

def create_data_augmentation():
    """Create ImageDataGenerator with augmentation for training"""
    return ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        fill_mode='nearest',
        brightness_range=[0.8, 1.2]
    )


def create_test_data_generator():
    """Create ImageDataGenerator for test/validation without augmentation"""
    return ImageDataGenerator(rescale=1.0 / 255.0)


def load_datasets():
    """Load train and test datasets with generators"""
    if not TRAIN_DIR.exists():
        raise FileNotFoundError(f"Training data not found at: {TRAIN_DIR}")
    if not TEST_DIR.exists():
        raise FileNotFoundError(f"Test data not found at: {TEST_DIR}")
    
    # Training data generator with augmentation
    train_augmentor = create_data_augmentation()
    train_ds = train_augmentor.flow_from_directory(
        directory=str(TRAIN_DIR),
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True,
        seed=42
    )
    
    # Test data generator without augmentation
    test_augmentor = create_test_data_generator()
    test_ds = test_augmentor.flow_from_directory(
        directory=str(TEST_DIR),
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False,
        seed=42
    )
    
    class_names = list(train_ds.class_indices.keys())
    num_classes = len(class_names)
    
    print(f"[INFO] Classes: {class_names}")
    print(f"[INFO] Number of classes: {num_classes}")
    print(f"[INFO] Training samples: {train_ds.samples}")
    print(f"[INFO] Test samples: {test_ds.samples}")
    
    return train_ds, test_ds, class_names, num_classes



# ============================================================================
# MODEL BUILDING
# ============================================================================

def build_model(num_classes: int):
    """
    Build CNN using EfficientNetB0 with proper input configuration
    Compatible with modern TensorFlow/Keras versions
    """
    print(f"[INFO] Building EfficientNetB0 model for {num_classes} classes...")
    
    # Load pre-trained EfficientNetB0 (without top classification layer)
    try:
        base_model = EfficientNetB0(
            input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
            include_top=False,
            weights='imagenet'
        )
        print("[INFO] Loaded EfficientNetB0 with ImageNet weights")
    except Exception as e:
        print(f"[WARNING] Could not load ImageNet weights: {e}")
        print("[INFO] Using randomly initialized weights")
        base_model = EfficientNetB0(
            input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
            include_top=False,
            weights=None
        )
    
    # Freeze base model layers
    base_model.trainable = False
    
    # Build the complete model
    # IMPORTANT: Use Input(shape=...) NOT Input(batch_shape=...)
    inputs = keras.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
    
    # Apply preprocessing
    x = keras.applications.efficientnet.preprocess_input(inputs)
    
    # Base model
    x = base_model(x, training=False)
    
    # Custom classification head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    
    # Output layer with softmax
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    # Create model
    model = keras.Model(inputs=inputs, outputs=outputs)
    
    # Compile with appropriate loss for multi-class classification
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"[INFO] Model built successfully")
    print(f"[INFO] Total parameters: {model.count_params():,}")
    
    return model


# ============================================================================
# TRAINING
# ============================================================================

def train_model(model, train_ds, test_ds):
    """Train the model with callbacks"""
    print("[INFO] Starting training...")
    
    # Callbacks
    early_stop = EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_accuracy',
        factor=0.5,
        patience=2,
        min_lr=1e-7,
        verbose=1
    )
    
    # Train the model
    history = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=EPOCHS,
        callbacks=[early_stop, reduce_lr],
        verbose=1
    )
    
    return history


# ============================================================================
# EVALUATION & VISUALIZATION
# ============================================================================

def evaluate_and_plot(model, test_ds, class_names):
    """Evaluate model and create visualizations.
    IMPORTANT: Don't iterate over `test_ds` directly; it's an infinite generator.
    Use a fixed number of steps and `model.predict` instead.
    """
    print("[INFO] Evaluating model...")

    # Number of samples and steps
    num_samples = test_ds.samples
    batch_size = test_ds.batch_size
    steps = int(np.ceil(num_samples / float(batch_size)))

    # Predictions for the whole test set
    preds = model.predict(test_ds, steps=steps, verbose=1)
    y_pred = np.argmax(preds, axis=1)
    y_pred_proba = preds

    # True labels come from the directory iterator (since shuffle=False)
    y_true = test_ds.classes[:len(y_pred)]
    
    # Classification metrics
    print("\n[INFO] Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title('CNN Confusion Matrix')
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / 'confusion_matrix.png', dpi=150, bbox_inches='tight')
    print(f"[INFO] Saved confusion matrix to {PLOTS_DIR / 'confusion_matrix.png'}")
    plt.close()
    
    return y_true, y_pred, y_pred_proba


def plot_training_history(history):
    """Plot training history"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy
    ax1.plot(history.history['accuracy'], label='Train Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.legend()
    ax1.grid()
    
    # Loss
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Val Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.set_title('Model Loss')
    ax2.legend()
    ax2.grid()
    
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / 'training_history.png', dpi=150, bbox_inches='tight')
    print(f"[INFO] Saved training history to {PLOTS_DIR / 'training_history.png'}")
    plt.close()


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "="*70)
    print("IMPROVED CNN TRAINING FOR SOIL TYPE PREDICTION")
    print("Architecture: EfficientNetB0 Transfer Learning")
    print("="*70 + "\n")
    
    # Load datasets
    print("[INFO] Loading datasets...")
    train_ds, test_ds, class_names, num_classes = load_datasets()
    
    # Build model
    print("\n[INFO] Building model...")
    model = build_model(num_classes)
    
    # Train model
    print("\n[INFO] Training model...")
    history = train_model(model, train_ds, test_ds)
    
    # Plot training history
    print("\n[INFO] Plotting training history...")
    plot_training_history(history)
    
    # Evaluate and visualize
    print("\n[INFO] Evaluating model...")
    y_true, y_pred, y_pred_proba = evaluate_and_plot(model, test_ds, class_names)
    
    # Calculate accuracy
    accuracy = np.mean(y_true == y_pred)
    print(f"\n[INFO] Test Accuracy: {accuracy:.4f}")
    
    # Save model
    print(f"\n[INFO] Saving model to {MODEL_OUT}...")
    model.save(str(MODEL_OUT))
    print(f"[SUCCESS] Model saved: {MODEL_OUT}")
    
    # Save class names
    import json
    class_names_file = Path("models/cnn_class_names.json")
    with open(class_names_file, 'w') as f:
        json.dump(class_names, f)
    print(f"[INFO] Class names saved to {class_names_file}")
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
