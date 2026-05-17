"""Generate one Gujarat Lab train-vs-test graph with a classifier line.

Output:
- data/train_vs_test_classifier_line.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "DATA_SET_WITH_CROP_TYPE.xlsx"
OUT_DIR = ROOT / "data"
OUT_PATH = OUT_DIR / "train_vs_test_classifier_line.png"


def find_columns(df: pd.DataFrame):
    label_col = None
    for col in df.columns:
        if col.lower() in {"crop", "crop_type", "label"}:
            label_col = col
            break

    if label_col is None:
        raise ValueError("Could not find label column (crop/crop_type/label).")

    wanted = ["N", "P", "K", "pH", "temperature", "humidity", "rainfall"]
    feature_cols = []
    for feature_name in wanted:
        for col in df.columns:
            if col.lower() == feature_name.lower():
                feature_cols.append(col)
                break

    if not feature_cols:
        raise ValueError("No supported feature columns found.")

    return feature_cols, label_col


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(DATA_PATH)
    feature_cols, label_col = find_columns(df)

    X = df[feature_cols].to_numpy()
    y = df[label_col].astype(str).to_numpy()

    X_train, X_test, _, _ = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    split_labels_train = np.zeros(len(X_train), dtype=int)
    split_labels_test = np.ones(len(X_test), dtype=int)

    X_all = np.vstack([X_train, X_test])
    split_labels = np.concatenate([split_labels_train, split_labels_test])

    scaler = StandardScaler()
    X_all_scaled = scaler.fit_transform(X_all)

    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_all_scaled)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_2d, split_labels)

    pred = clf.predict(X_2d)
    prob_test = clf.predict_proba(X_2d)[:, 1]
    acc = accuracy_score(split_labels, pred)
    auc = roc_auc_score(split_labels, prob_test)

    train_points = X_2d[: len(X_train)]
    test_points = X_2d[len(X_train) :]

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(
        train_points[:, 0],
        train_points[:, 1],
        s=38,
        alpha=0.78,
        label="Training data",
        marker="o",
    )
    ax.scatter(
        test_points[:, 0],
        test_points[:, 1],
        s=46,
        alpha=0.9,
        label="Testing data",
        marker="o",
    )

    train_sorted_idx = np.argsort(train_points[:, 0])
    test_sorted_idx = np.argsort(test_points[:, 0])
    train_sorted = train_points[train_sorted_idx]
    test_sorted = test_points[test_sorted_idx]

    ax.plot(
        train_sorted[:, 0],
        train_sorted[:, 1],
        color="tab:blue",
        linewidth=1.4,
        alpha=0.55,
        marker="o",
        markersize=3,
        label="Training line+dots",
    )
    ax.plot(
        test_sorted[:, 0],
        test_sorted[:, 1],
        color="tab:orange",
        linewidth=1.6,
        alpha=0.8,
        marker="o",
        markersize=3.2,
        label="Testing line+dots",
    )

    x_min, x_max = X_2d[:, 0].min() - 1.0, X_2d[:, 0].max() + 1.0
    y_min, y_max = X_2d[:, 1].min() - 1.0, X_2d[:, 1].max() + 1.0
    coef = clf.coef_[0]
    intercept = clf.intercept_[0]

    def boundary_segment_in_box(a, b, c, x0, x1, y0, y1):
        points = []

        if abs(b) > 1e-12:
            y_left = -(a * x0 + c) / b
            if y0 <= y_left <= y1:
                points.append((x0, y_left))
            y_right = -(a * x1 + c) / b
            if y0 <= y_right <= y1:
                points.append((x1, y_right))

        if abs(a) > 1e-12:
            x_bottom = -(b * y0 + c) / a
            if x0 <= x_bottom <= x1:
                points.append((x_bottom, y0))
            x_top = -(b * y1 + c) / a
            if x0 <= x_top <= x1:
                points.append((x_top, y1))

        unique_points = []
        for px, py in points:
            duplicate = False
            for ux, uy in unique_points:
                if abs(px - ux) < 1e-8 and abs(py - uy) < 1e-8:
                    duplicate = True
                    break
            if not duplicate:
                unique_points.append((px, py))

        if len(unique_points) >= 2:
            return unique_points[0], unique_points[1]
        return None

    segment = boundary_segment_in_box(coef[0], coef[1], intercept, x_min, x_max, y_min, y_max)
    if segment is not None:
        (x1, y1), (x2, y2) = segment
        ax.plot([x1, x2], [y1, y2], color="red", linewidth=3.2, label="Classifier line")
    else:
        x_center = (x_min + x_max) / 2.0
        y_center = (y_min + y_max) / 2.0
        ax.plot(
            [x_center - 0.2, x_center + 0.2],
            [y_center, y_center],
            color="red",
            linewidth=3.2,
            label="Classifier line",
        )

    ax.set_title("Gujarat Lab Dataset: Training vs Testing Split")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.legend(loc="best")
    ax.grid(alpha=0.22)

    text = f"Split-separation Acc: {acc:.3f} | AUC: {auc:.3f}"
    ax.text(0.02, 0.98, text, transform=ax.transAxes, va="top")

    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=180)
    plt.close(fig)

    print(f"Saved graph: {OUT_PATH}")
    print(f"Train/Test separation -> accuracy: {acc:.4f}, auc: {auc:.4f}")


if __name__ == "__main__":
    main()
