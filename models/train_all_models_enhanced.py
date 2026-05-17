"""
Enhanced ML Training Pipeline with Advanced Visualizations
Trains all models on both datasets and generates comprehensive analytics
"""
import sys
from pathlib import Path as _P, Path
ROOT = _P(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import os
import pickle
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except Exception:
    LGBMClassifier = None

try:
    from catboost import CatBoostClassifier
except Exception:
    CatBoostClassifier = None

import matplotlib.pyplot as plt
import seaborn as sns

# Import advanced visualization functions
sys.path.insert(0, str(ROOT / "utils"))
try:
    from advanced_metrics import (
        plot_per_class_metrics_heatmap,
        plot_model_radar_chart,
        plot_confusion_matrix_detailed,
        plot_model_metrics_bars,
    )
except ImportError:
    print("⚠ advanced_metrics not available, skipping advanced plots")
    plot_per_class_metrics_heatmap = None
    plot_model_radar_chart = None
    plot_confusion_matrix_detailed = None
    plot_model_metrics_bars = None

MODEL_DIR = Path("models")

def load_dataset(csv_path: str, is_gujart: bool = False):
    """Load and preprocess dataset."""
    if is_gujart:
        df = pd.read_excel(csv_path)
    else:
        df = pd.read_csv(csv_path)
    
    # Identify label column
    label_col = None
    for c in df.columns:
        if c.lower() in ("crop", "crop_type", "label"):
            label_col = c
            break
    if not label_col:
        raise ValueError(f"No label column found in {csv_path}")
    
    # Identify feature columns
    feature_cols = []
    for name in ["N", "P", "K", "pH", "temperature", "humidity", "rainfall"]:
        for c in df.columns:
            if c.lower() == name.lower():
                feature_cols.append(c)
                break
    
    if len(feature_cols) < 3:
        raise ValueError(f"Not enough features in {csv_path}")
    
    X = df[feature_cols].values.astype(float)
    y = df[label_col].values
    
    return X, y, feature_cols, label_col, df

def build_models():
    """Build all 5 models."""
    models = {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42))
        ]),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    }
    if XGBClassifier:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1, 
            subsample=0.8, colsample_bytree=0.8, n_jobs=-1, 
            verbosity=0, random_state=42
        )
    if LGBMClassifier:
        models["LightGBM"] = LGBMClassifier(
            n_estimators=300, learning_rate=0.1, verbosity=-1, random_state=42
        )
    if CatBoostClassifier:
        models["CatBoost"] = CatBoostClassifier(
            iterations=300, learning_rate=0.1, depth=6, verbose=False, random_state=42
        )
    return models

def evaluate_models(models, X_train, X_test, y_train, y_test, le):
    """Train and evaluate all models."""
    rows = []
    best_f1 = -1
    best_model_name = None
    best_model_obj = None
    best_y_pred = None
    training_times = {}
    trained_models_dict = {}  # Store all trained models
    
    for name, clf in models.items():
        try:
            print(f"  Training {name}...")
            start_time = time.time()
            clf.fit(X_train, y_train)
            elapsed = time.time() - start_time
            training_times[name] = elapsed
            trained_models_dict[name] = clf  # Store trained model
            
            y_pred = clf.predict(X_test)
            
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
            rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
            f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
            
            rows.append({"model": name, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1})
            print(f"    ✓ {name}: Accuracy={acc:.4f}, F1={f1:.4f} ({elapsed:.2f}s)")
            
            if f1 > best_f1:
                best_f1 = f1
                best_model_name = name
                best_model_obj = clf
                best_y_pred = y_pred
        except Exception as e:
            print(f"    ✗ {name} failed: {e}")
    
    return pd.DataFrame(rows), best_model_name, best_model_obj, best_y_pred, y_test, training_times, trained_models_dict

def train_on_dataset(dataset_name, csv_path, is_gujart=False):
    """Train all models on a single dataset."""
    print(f"\n{'='*60}")
    print(f"Training on: {dataset_name}")
    print(f"{'='*60}")
    
    if not Path(csv_path).exists():
        print(f"⚠ Dataset not found: {csv_path}")
        return False
    
    # Load dataset
    X, y, feature_cols, label_col, df = load_dataset(csv_path, is_gujart)
    print(f"✓ Loaded {len(df)} samples with {len(feature_cols)} features")
    print(f"  Classes: {np.unique(y)}")
    
    # Encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )
    print(f"✓ Train: {len(X_train)}, Test: {len(X_test)}")
    
    # Build and train models
    models = build_models()
    metrics_df, best_name, best_clf, best_y_pred, y_test_actual, training_times, trained_models = evaluate_models(
        models, X_train, X_test, y_train, y_test, le
    )
    
    print(f"\n✓ Best Model: {best_name}")
    print("\nMetrics Summary:")
    print(metrics_df.to_string())
    
    # Determine output prefix
    prefix = "gujarat" if is_gujart else "crop"
    
    # Save metrics
    metrics_path = MODEL_DIR / f"{prefix}_ml_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\n✓ Saved metrics: {metrics_path}")
    
    # Save best model bundle
    bundle = {"model": best_clf, "label_encoder": le, "feature_cols": feature_cols}
    model_path = MODEL_DIR / f"{prefix}_ml_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"✓ Saved model bundle: {model_path}")
    
    # Plot metrics
    plots_dir = MODEL_DIR / f"{prefix}_ml_plots"
    os.makedirs(plots_dir, exist_ok=True)
    
    # 1. Standard metrics comparison
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for idx, metric in enumerate(["accuracy", "precision", "recall", "f1"]):
        ax = axes[idx // 2, idx % 2]
        sns.barplot(data=metrics_df, x="model", y=metric, ax=ax, palette="husl")
        ax.set_title(f"{metric.capitalize()} Comparison ({dataset_name})")
        ax.set_ylabel(metric.capitalize())
        ax.set_ylim([0.7, 1.05])
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    plt.tight_layout()
    metrics_plot = plots_dir / "metrics_comparison.png"
    plt.savefig(metrics_plot, dpi=150)
    plt.close()
    print(f"✓ Saved metrics plot: {metrics_plot}")
    
    # 2. Confusion matrix (standard)
    cm = confusion_matrix(y_test_actual, best_y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=le.classes_, yticklabels=le.classes_)
    ax.set_title(f"Confusion Matrix - {best_name} ({dataset_name})")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.tight_layout()
    cm_plot = plots_dir / "confusion_matrix.png"
    plt.savefig(cm_plot, dpi=150)
    plt.close()
    print(f"✓ Saved confusion matrix: {cm_plot}")
    
    # 3. Feature importance (from best model or RandomForest if best doesn't have it)
    importances = None
    importance_model_name = best_name
    
    if hasattr(best_clf, 'feature_importances_'):
        importances = best_clf.feature_importances_
    elif isinstance(best_clf, CatBoostClassifier):
        try:
            importances = best_clf.get_feature_importance()
        except:
            importances = None
    
    # If best model doesn't have importance, use RandomForest
    if importances is None and "RandomForest" in trained_models:
        try:
            rf_clf = trained_models.get("RandomForest")
            if rf_clf and hasattr(rf_clf, 'feature_importances_'):
                importances = rf_clf.feature_importances_
                importance_model_name = "RandomForest"
        except:
            pass
    
    if importances is not None:
        try:
            order = np.argsort(importances)[::-1]
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.barplot(x=importances[order], y=np.array(feature_cols)[order], ax=ax, palette="viridis")
            ax.set_title(f"Feature Importance - {importance_model_name} ({dataset_name})")
            ax.set_xlabel("Importance")
            plt.tight_layout()
            fi_plot = plots_dir / "feature_importance.png"
            plt.savefig(fi_plot, dpi=150)
            plt.close()
            print(f"✓ Saved feature importance: {fi_plot}")
        except Exception as e:
            print(f"  ⚠ Could not generate feature importance: {e}")
    else:
        print(f"  ⚠ No feature importance available (best model: {best_name})")
    
    # ===== ADVANCED GRAPHS =====
    
    # 4. Per-class metrics heatmap
    if plot_per_class_metrics_heatmap:
        try:
            fig = plot_per_class_metrics_heatmap(y_test_actual, best_y_pred, le.classes_)
            per_class_plot = plots_dir / "per_class_metrics_heatmap.png"
            plt.savefig(per_class_plot, dpi=150)
            plt.close()
            print(f"✓ Saved per-class metrics heatmap: {per_class_plot}")
        except Exception as e:
            print(f"  ⚠ Could not generate per-class heatmap: {e}")
    
    # 5. Detailed confusion matrix
    if plot_confusion_matrix_detailed:
        try:
            fig = plot_confusion_matrix_detailed(y_test_actual, best_y_pred, le.classes_)
            detailed_cm_plot = plots_dir / "confusion_matrix_detailed.png"
            plt.savefig(detailed_cm_plot, dpi=150)
            plt.close()
            print(f"✓ Saved detailed confusion matrix: {detailed_cm_plot}")
        except Exception as e:
            print(f"  ⚠ Could not generate detailed confusion matrix: {e}")
    
    # 6. Model radar chart
    if plot_model_radar_chart:
        try:
            fig = plot_model_radar_chart(metrics_df)
            radar_plot = plots_dir / "model_radar_chart.png"
            plt.savefig(radar_plot, dpi=150)
            plt.close()
            print(f"✓ Saved model radar chart: {radar_plot}")
        except Exception as e:
            print(f"  ⚠ Could not generate radar chart: {e}")
    
    # 7. All metrics bars
    if plot_model_metrics_bars:
        try:
            fig = plot_model_metrics_bars(metrics_df)
            metrics_bars_plot = plots_dir / "all_metrics_bars.png"
            plt.savefig(metrics_bars_plot, dpi=150)
            plt.close()
            print(f"✓ Saved all metrics bar chart: {metrics_bars_plot}")
        except Exception as e:
            print(f"  ⚠ Could not generate metrics bars: {e}")
    
    # 8. Training time comparison
    if training_times:
        try:
            fig, ax = plt.subplots(figsize=(8, 5))
            models_list = list(training_times.keys())
            times = list(training_times.values())
            bars = ax.barh(models_list, times, color='coral', edgecolor='black', alpha=0.7)
            for i, (bar, t) in enumerate(zip(bars, times)):
                ax.text(t, i, f' {t:.2f}s', va='center')
            ax.set_xlabel("Training Time (seconds)")
            ax.set_title(f"Model Training Time ({dataset_name})")
            ax.grid(axis='x', alpha=0.3)
            plt.tight_layout()
            time_plot = plots_dir / "training_time_comparison.png"
            plt.savefig(time_plot, dpi=150)
            plt.close()
            print(f"✓ Saved training time comparison: {time_plot}")
        except Exception as e:
            print(f"  ⚠ Could not generate training time plot: {e}")
    
    return True

def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    print("\n" + "="*60)
    print("[UNIFIED ML TRAINING PIPELINE - Enhanced]")
    print("Training all models on both datasets with advanced analytics")
    print("="*60)
    
    # Train on Crop Recommendation dataset
    success_crop = train_on_dataset(
        "Crop_recommendation.csv (All India)",
        "data/Crop_recommendation.csv",
        is_gujart=False
    )
    
    # Train on Gujarat dataset
    success_gujart = train_on_dataset(
        "DATA_SET_WITH_CROP_TYPE.xlsx (Gujarat)",
        "data/DATA_SET_WITH_CROP_TYPE.xlsx",
        is_gujart=True
    )
    
    print("\n" + "="*60)
    print("[TRAINING COMPLETE - ENHANCED VERSION]")
    print("="*60)
    print(f"Crop Dataset: {'Success' if success_crop else 'Failed'}")
    print(f"Gujarat Dataset: {'Success' if success_gujart else 'Failed'}")
    print("\nGenerated artifacts:")
    print("  • crop_ml_metrics.csv / gujarat_ml_metrics.csv")
    print("  • crop_ml_model.pkl / gujarat_ml_model.pkl")
    print("  • crop_ml_plots/ / gujarat_ml_plots/ with:")
    print("    - metrics_comparison.png")
    print("    - confusion_matrix.png")
    print("    - confusion_matrix_detailed.png")
    print("    - feature_importance.png")
    print("    - per_class_metrics_heatmap.png")
    print("    - model_radar_chart.png")
    print("    - all_metrics_bars.png")
    print("    - training_time_comparison.png")

if __name__ == "__main__":
    main()
