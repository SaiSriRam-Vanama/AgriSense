import os
from pathlib import Path

import sys
from pathlib import Path as _P
ROOT = _P(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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

import joblib

from utils.metrics_loader import plot_model_comparison, plot_confusion_matrix, plot_feature_importance


DATA_CSV = Path("data/Crop_recommendation.csv")
MODEL_OUT = Path("models/catboost_crop_model.pkl")
PLOT_COMPARE = Path("models/ml_model_comparison.png")
PLOT_CM = Path("models/catboost_confusion_matrix.png")
PLOT_FI = Path("models/catboost_feature_importance.png")
METRICS_CSV = Path("models/ml_metrics.csv")


def load_dataset():
    df = pd.read_csv(DATA_CSV)
    # Identify label column (commonly 'label' or 'crop')
    label_col = None
    for c in df.columns:
        if c.lower() in ("label", "crop"):
            label_col = c
            break
    if not label_col:
        raise ValueError("Dataset must contain a 'label' or 'crop' column.")
    feature_cols = []
    for name in ["N", "P", "K", "pH", "temperature", "humidity", "rainfall"]:
        for c in df.columns:
            if c.lower() == name.lower():
                feature_cols.append(c)
                break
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
        models["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, n_jobs=-1)
    if LGBMClassifier:
        models["LightGBM"] = LGBMClassifier(n_estimators=300, learning_rate=0.1)
    if CatBoostClassifier:
        models["CatBoost"] = CatBoostClassifier(iterations=500, learning_rate=0.1, depth=6, verbose=False)
    return models


def evaluate_models(models, X_train, X_test, y_train, y_test):
    rows = []
    best_model_name = None
    best_f1 = -1
    best_model = None
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted")
        f1 = f1_score(y_test, y_pred, average="weighted")
        rows.append({"model": name, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1})
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model = clf
    return pd.DataFrame(rows), best_model_name, best_model


def main():
    os.makedirs("models", exist_ok=True)
    X, y, feature_cols, label_col, df = load_dataset()
    # Encode string labels to integers for models like XGBoost/LightGBM
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    models = build_models()
    metrics_df, best_name, best_model = evaluate_models(models, X_train, X_test, y_train, y_test)
    metrics_df.to_csv(METRICS_CSV, index=False)

    # Comparison plot
    fig = plot_model_comparison(metrics_df)
    fig.savefig(PLOT_COMPARE)

    # Confusion matrix for best model (use encoded ints; show class names as ticks)
    y_pred_best = best_model.predict(X_test)
    class_names = le.classes_.tolist()
    fig_cm = plot_confusion_matrix(y_test.tolist(), y_pred_best.tolist(), class_names)
    fig_cm.savefig(PLOT_CM)

    # Save CatBoost model if available; otherwise save best model
    model_bundle = {"model": best_model, "label_encoder": le, "feature_cols": feature_cols}
    if isinstance(best_model, CatBoostClassifier) if CatBoostClassifier else False:
        joblib.dump(model_bundle, MODEL_OUT)
        # Feature importance
        importances = best_model.get_feature_importance()
        fig_fi = plot_feature_importance(importances, feature_cols)
        fig_fi.savefig(PLOT_FI)
        print(f"Saved CatBoost model bundle to {MODEL_OUT}")
    else:
        joblib.dump(model_bundle, MODEL_OUT)
        print(f"CatBoost unavailable or not best; saved {best_name} bundle to {MODEL_OUT}")

    print("Saved metrics:", METRICS_CSV)
    print("Saved plots:", PLOT_COMPARE, PLOT_CM)


if __name__ == "__main__":
    main()
