"""Create a publication-quality actual-vs-predicted scatter plot.

The script trains a regression model on the Kaggle crop recommendation dataset
for one shared numeric target, applies it to the Gujarat lab dataset, and saves
an actual-vs-predicted scatter plot with a y=x reference line plus R^2 and RMSE.

Example:
    python tools/plot_gujarat_kaggle_regression_scatter.py --target rainfall
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import AutoMinorLocator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]
KAGGLE_DATA_PATH = ROOT / "data" / "Crop_recommendation.csv"
GUJARAT_DATA_PATH = ROOT / "data" / "DATA_SET_WITH_CROP_TYPE.xlsx"
OUTPUT_DIR = ROOT / "models" / "gujarat_analytics"


def canonical_name(name: str) -> str:
    compact = "".join(ch for ch in name.lower().strip() if ch.isalnum())
    aliases = {
        "ph": "ph",
        "temperature": "temperature",
        "humidity": "humidity",
        "rainfall": "rainfall",
        "n": "n",
        "p": "p",
        "k": "k",
        "croptype": "crop_type",
        "crop": "crop_type",
        "label": "label",
    }
    return aliases.get(compact, compact)


def rename_with_canonical_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = df.copy()
    renamed.columns = [canonical_name(col) for col in df.columns]
    return renamed


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not KAGGLE_DATA_PATH.exists():
        raise FileNotFoundError(f"Kaggle dataset not found: {KAGGLE_DATA_PATH}")
    if not GUJARAT_DATA_PATH.exists():
        raise FileNotFoundError(f"Gujarat dataset not found: {GUJARAT_DATA_PATH}")

    kaggle_df = rename_with_canonical_columns(pd.read_csv(KAGGLE_DATA_PATH))
    gujarat_df = rename_with_canonical_columns(pd.read_excel(GUJARAT_DATA_PATH))
    return kaggle_df, gujarat_df


def shared_numeric_columns(kaggle_df: pd.DataFrame, gujarat_df: pd.DataFrame) -> list[str]:
    kaggle_numeric = set(kaggle_df.select_dtypes(include=[np.number]).columns)
    gujarat_numeric = set(gujarat_df.select_dtypes(include=[np.number]).columns)
    shared = sorted(kaggle_numeric & gujarat_numeric)
    if not shared:
        raise ValueError("No shared numeric columns were found between the datasets.")
    return shared


def build_regression_pipeline(feature_columns: list[str]) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                ]),
                feature_columns,
            )
        ],
        remainder="drop",
    )

    model = RandomForestRegressor(
        n_estimators=500,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def train_and_predict(target_column: str) -> tuple[np.ndarray, np.ndarray]:
    kaggle_df, gujarat_df = load_datasets()
    shared_columns = shared_numeric_columns(kaggle_df, gujarat_df)

    target_key = canonical_name(target_column)
    if target_key not in shared_columns:
        options = ", ".join(shared_columns)
        raise ValueError(
            f"Target '{target_column}' is not a shared numeric column. Choose one of: {options}"
        )

    feature_columns = [col for col in shared_columns if col != target_key]
    if not feature_columns:
        raise ValueError("At least one predictor column is required to train the regression model.")

    train_df = kaggle_df[feature_columns + [target_key]].dropna(subset=[target_key]).copy()
    test_df = gujarat_df[feature_columns + [target_key]].dropna(subset=[target_key]).copy()
    if train_df.empty:
        raise ValueError("No Kaggle training rows remain after filtering missing target values.")
    if test_df.empty:
        raise ValueError("No Gujarat rows remain after filtering missing target values.")

    pipeline = build_regression_pipeline(feature_columns)
    pipeline.fit(train_df[feature_columns], train_df[target_key])

    actual = test_df[target_key].to_numpy(dtype=float)
    predicted = pipeline.predict(test_df[feature_columns]).astype(float)
    return actual, predicted


def create_publication_plot(
    actual: np.ndarray,
    predicted: np.ndarray,
    target_column: str,
    output_path: Path,
) -> tuple[float, float]:
    sns.set_theme(
        style="whitegrid",
        context="paper",
        font="DejaVu Serif",
        rc={
            "axes.titlesize": 15,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
        },
    )

    r2 = r2_score(actual, predicted)
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))

    min_value = float(min(actual.min(), predicted.min()))
    max_value = float(max(actual.max(), predicted.max()))
    span = max_value - min_value
    padding = 0.06 * span if span > 0 else 1.0
    lower = min_value - padding
    upper = max_value + padding

    fig, ax = plt.subplots(figsize=(7.2, 7.2), constrained_layout=True)
    ax.scatter(
        actual,
        predicted,
        s=52,
        color="#1f5aa6",
        alpha=0.82,
        edgecolors="white",
        linewidths=0.7,
    )
    ax.plot(
        [lower, upper],
        [lower, upper],
        color="#c62828",
        linestyle=(0, (6, 4)),
        linewidth=2.0,
        label="Perfect prediction (y = x)",
    )

    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"Actual {target_column.title()} (Gujarat lab dataset)")
    ax.set_ylabel(f"Predicted {target_column.title()} (Kaggle-trained model)")
    ax.set_title(f"Actual vs Predicted {target_column.title()}")

    ax.grid(True, which="major", color="#b0bec5", alpha=0.45, linewidth=0.7)
    ax.grid(True, which="minor", color="#cfd8dc", alpha=0.35, linewidth=0.5)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#d0d7de")

    metrics_text = f"$R^2 = {r2:.3f}$\nRMSE = {rmse:.3f}\n$n = {len(actual)}$"
    ax.text(
        0.04,
        0.96,
        metrics_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "#90a4ae",
            "alpha": 0.96,
        },
    )

    for spine in ax.spines.values():
        spine.set_linewidth(0.9)
        spine.set_color("#455a64")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return r2, rmse


def save_predictions(actual: np.ndarray, predicted: np.ndarray, output_path: Path) -> None:
    prediction_table = pd.DataFrame(
        {
            "actual": actual,
            "predicted": predicted,
        }
    )
    prediction_table.to_csv(output_path, index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target",
        required=True,
        help="Shared numeric target column to predict, for example: rainfall, humidity, temperature, p, k, n, ph.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output image path. Defaults to models/gujarat_analytics/<target>_actual_vs_predicted.png",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target_key = canonical_name(args.target)
    output_path = args.output or OUTPUT_DIR / f"{target_key}_actual_vs_predicted.png"
    prediction_path = output_path.with_name(f"{output_path.stem}_values.csv")

    actual, predicted = train_and_predict(target_key)
    r2, rmse = create_publication_plot(actual, predicted, target_key, output_path)
    save_predictions(actual, predicted, prediction_path)

    print(f"Saved figure: {output_path}")
    print(f"Saved values: {prediction_path}")
    print(f"R2: {r2:.4f}")
    print(f"RMSE: {rmse:.4f}")


if __name__ == "__main__":
    main()