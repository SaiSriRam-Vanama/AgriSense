"""
Train ML models on Gujarat soil dataset (Dataset-2).
This is for faculty analysis and publication graphs.
"""
import sys
from pathlib import Path as _P, Path
ROOT = _P(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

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

GUJARAT_CSV = Path("data/DATA_SET_WITH_CROP_TYPE.xlsx")
MODEL_DIR = Path("models")
PLOTS_DIR = MODEL_DIR / "gujarat_analytics"

def load_gujarat_dataset():
    """Load Gujarat soil dataset from Excel."""
    if not GUJARAT_CSV.exists():
        raise FileNotFoundError(f"{GUJARAT_CSV} not found. Please provide Gujarat soil metrics dataset.")
    
    df = pd.read_excel(GUJARAT_CSV)
    
    # Identify label column (crop type)
    label_col = None
    for c in df.columns:
        if c.lower() in ("crop", "crop_type", "label"):
            label_col = c
            break
    if not label_col:
        raise ValueError("Dataset must contain a 'crop', 'crop_type', or 'label' column.")
    
    # Identify feature columns
    feature_cols = []
    for name in ["N", "P", "K", "pH", "temperature", "humidity", "rainfall"]:
        for c in df.columns:
            if c.lower() == name.lower():
                feature_cols.append(c)
                break
    
    if len(feature_cols) == 0:
        raise ValueError("Dataset must contain soil metric columns (N, P, K, pH, temperature, humidity, rainfall).")
    
    X = df[feature_cols].values
    y = df[label_col].values
    return X, y, feature_cols, label_col, df

def build_models():
    models = {
        "LogReg": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000))
        ]),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
    }
    if XGBClassifier:
        models["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, n_jobs=-1, verbose=0)
    if LGBMClassifier:
        models["LightGBM"] = LGBMClassifier(n_estimators=300, learning_rate=0.1, verbose=-1)
    if CatBoostClassifier:
        models["CatBoost"] = CatBoostClassifier(iterations=500, learning_rate=0.1, depth=6, verbose=False)
    return models

def evaluate_models(models, X_train, X_test, y_train, y_test):
    rows = []
    results = {}
    best_f1 = -1
    best_model_name = None
    best_model_obj = None
    best_y_pred = None
    
    for name, clf in models.items():
        print(f"Training {name}...")
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        
        rows.append({"model": name, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1})
        results[name] = {"predictions": y_pred, "clf": clf}
        
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model_obj = clf
            best_y_pred = y_pred
    
    return pd.DataFrame(rows), best_model_name, best_model_obj, best_y_pred, y_test

def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    
    print("Loading Gujarat dataset...")
    X, y, feature_cols, label_col, df = load_gujarat_dataset()
    
    # Encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )
    
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    # Build and evaluate models
    models = build_models()
    metrics_df, best_name, best_clf, best_y_pred, y_test_actual = evaluate_models(
        models, X_train, X_test, y_train, y_test
    )
    
    print("\nMetrics:")
    print(metrics_df)
    metrics_df.to_csv(MODEL_DIR / "gujarat_ml_metrics.csv", index=False)
    
    # Plot metrics
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for idx, metric in enumerate(["accuracy", "precision", "recall", "f1"]):
        ax = axes[idx // 2, idx % 2]
        sns.barplot(data=metrics_df, x="model", y=metric, ax=ax, palette="husl")
        ax.set_title(f"{metric.capitalize()} Comparison")
        ax.set_ylabel(metric.capitalize())
        ax.set_ylim([0.85, 1.0])
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "metrics_comparison.png", dpi=150)
    print("Saved metrics comparison plot.")
    
    # Confusion matrix for best model
    cm = confusion_matrix(y_test_actual, best_y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=le.classes_, yticklabels=le.classes_)
    ax.set_title(f"Confusion Matrix - {best_name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "best_model_confusion_matrix.png", dpi=150)
    print("Saved confusion matrix.")
    
    # Feature importance for tree-based models
    if hasattr(best_clf, 'feature_importances_'):
        importances = best_clf.feature_importances_
        order = np.argsort(importances)[::-1]
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(x=importances[order], y=np.array(feature_cols)[order], ax=ax)
        ax.set_title(f"Feature Importance - {best_name}")
        ax.set_xlabel("Importance")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "feature_importance.png", dpi=150)
        print("Saved feature importance plot.")
    elif isinstance(best_clf, CatBoostClassifier):
        importances = best_clf.get_feature_importance()
        order = np.argsort(importances)[::-1]
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(x=importances[order], y=np.array(feature_cols)[order], ax=ax)
        ax.set_title(f"Feature Importance - {best_name}")
        ax.set_xlabel("Importance")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "feature_importance.png", dpi=150)
        print("Saved feature importance plot.")
    
    # Save model bundle
    bundle = {"model": best_clf, "label_encoder": le, "feature_cols": feature_cols}
    with open(MODEL_DIR / "gujarat_ml_model.pkl", "wb") as f:
        pickle.dump(bundle, f)
    print(f"Saved {best_name} model bundle to models/gujarat_ml_model.pkl")

if __name__ == "__main__":
    main()
