from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report


def plot_cnn_history(history: Dict[str, List[float]]):
	"""
	Given a history dict with keys like 'accuracy', 'val_accuracy', 'loss', 'val_loss',
	return (fig_acc, fig_loss).
	"""
	acc = history.get("accuracy", [])
	val_acc = history.get("val_accuracy", [])
	loss = history.get("loss", [])
	val_loss = history.get("val_loss", [])
	epochs = range(1, max(len(acc), len(loss)) + 1)

	fig_acc, ax1 = plt.subplots(figsize=(6, 4))
	ax1.plot(epochs, acc, label="Train Acc")
	if val_acc:
		ax1.plot(epochs, val_acc, label="Val Acc")
	ax1.set_xlabel("Epoch")
	ax1.set_ylabel("Accuracy")
	ax1.set_title("Accuracy vs Epochs")
	ax1.legend()
	fig_acc.tight_layout()

	fig_loss, ax2 = plt.subplots(figsize=(6, 4))
	ax2.plot(epochs, loss, label="Train Loss")
	if val_loss:
		ax2.plot(epochs, val_loss, label="Val Loss")
	ax2.set_xlabel("Epoch")
	ax2.set_ylabel("Loss")
	ax2.set_title("Loss vs Epochs")
	ax2.legend()
	fig_loss.tight_layout()

	return fig_acc, fig_loss


def plot_confusion_matrix(y_true: List[int], y_pred: List[int], labels: List[str]):
	cm = confusion_matrix(y_true, y_pred)
	fig, ax = plt.subplots(figsize=(6, 5))
	sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
				xticklabels=labels, yticklabels=labels)
	ax.set_xlabel("Predicted")
	ax.set_ylabel("True")
	ax.set_title("Confusion Matrix")
	fig.tight_layout()
	return fig


def plot_model_comparison(metrics_df: pd.DataFrame):
	"""
	metrics_df columns: ['model', 'accuracy', 'precision', 'recall', 'f1']
	Returns a figure with grouped bars per metric.
	"""
	melt = metrics_df.melt(id_vars=["model"], value_vars=["accuracy", "precision", "recall", "f1"],
						   var_name="metric", value_name="score")
	fig, ax = plt.subplots(figsize=(8, 5))
	sns.barplot(data=melt, x="metric", y="score", hue="model", ax=ax)
	ax.set_title("Model Metrics Comparison")
	ax.set_ylabel("Score")
	ax.set_xlabel("")
	ax.legend(title="Model")
	fig.tight_layout()
	return fig


def plot_feature_importance(importances: List[float], feature_names: List[str]):
    order = np.argsort(importances)[::-1]
    imp = np.array(importances)[order]
    names = np.array(feature_names)[order]
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(x=imp, y=names, ax=ax)
    ax.set_title("Feature Importance (CatBoost)")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    return fig


def plot_feature_distributions(df: pd.DataFrame, feature_cols: List[str]):
    """
    Plot histograms + KDE for numeric features.
    Returns a figure with subplots for each feature.
    """
    n_features = len(feature_cols)
    cols_per_row = 3
    n_rows = (n_features + cols_per_row - 1) // cols_per_row
    fig, axes = plt.subplots(n_rows, cols_per_row, figsize=(14, 4 * n_rows))
    axes = axes.flatten() if n_features > 1 else [axes]
    
    for idx, col in enumerate(feature_cols):
        ax = axes[idx]
        if col in df.columns:
            df[col].hist(bins=30, ax=ax, edgecolor='black', alpha=0.7)
            ax.set_title(f"Distribution of {col}")
            ax.set_xlabel(col)
            ax.set_ylabel("Frequency")
    
    for idx in range(n_features, len(axes)):
        axes[idx].axis("off")
    
    fig.tight_layout()
    return fig


def plot_boxplots(df: pd.DataFrame, feature_cols: List[str]):
    """
    Box plots for numeric features to show spread/outliers.
    """
    n_features = len(feature_cols)
    cols_per_row = 3
    n_rows = (n_features + cols_per_row - 1) // cols_per_row
    fig, axes = plt.subplots(n_rows, cols_per_row, figsize=(14, 4 * n_rows))
    axes = axes.flatten() if n_features > 1 else [axes]
    
    for idx, col in enumerate(feature_cols):
        ax = axes[idx]
        if col in df.columns:
            df.boxplot(column=col, ax=ax)
            ax.set_title(f"Box Plot: {col}")
            ax.set_ylabel(col)
    
    for idx in range(n_features, len(axes)):
        axes[idx].axis("off")
    
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, feature_cols: List[str]):
    """
    Correlation heatmap for numeric features.
    """
    feature_data = df[feature_cols].select_dtypes(include=[np.number])
    corr = feature_data.corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, cbar_kws={"label": "Correlation"})
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    return fig


def get_classification_report(y_true: List[int], y_pred: List[int], labels: List[str]):
    """
    Generate classification report as a formatted string and DataFrame.
    """
    report_str = classification_report(y_true, y_pred, target_names=labels, zero_division=0)
    report_dict = classification_report(y_true, y_pred, target_names=labels, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report_dict).transpose()
    return report_str, report_df


def plot_classification_report(y_true: List[int], y_pred: List[int], labels: List[str]):
    """
    Visualize per-class metrics as a heatmap.
    Returns figure and DataFrame.
    """
    _, report_df = get_classification_report(y_true, y_pred, labels)
    # Remove weighted avg and macro avg rows
    report_df = report_df.drop(['weighted avg', 'macro avg'], errors='ignore')
    report_df = report_df[['precision', 'recall', 'f1-score']].astype(float)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(report_df, annot=True, fmt=".3f", cmap="RdYlGn", vmin=0, vmax=1, 
                ax=ax, cbar_kws={"label": "Score"}, linewidths=0.5)
    ax.set_title("Per-Class Classification Report")
    ax.set_ylabel("Class")
    fig.tight_layout()
    return fig, report_df


def plot_class_distribution(labels: np.ndarray, title: str = "Class Distribution"):
    """
    Plot class distribution as bar chart and show imbalance ratio.
    Returns figure and statistics.
    """
    unique, counts = np.unique(labels, return_counts=True)
    imbalance_ratio = max(counts) / (min(counts) + 1e-6)
    
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(range(len(unique)), counts, color='steelblue', edgecolor='black', alpha=0.7)
    ax.set_xticks(range(len(unique)))
    ax.set_xticklabels(unique, rotation=45, ha='right')
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom')
    
    fig.tight_layout()
    stats = {
        'total_samples': len(labels),
        'num_classes': len(unique),
        'imbalance_ratio': imbalance_ratio,
        'min_class_count': int(min(counts)),
        'max_class_count': int(max(counts))
    }
    return fig, stats


def plot_roc_curve(y_true: np.ndarray, y_pred_proba: np.ndarray, labels: List[str]):
    """
    Plot ROC curves for multi-class (One-vs-Rest approach).
    Returns figure.
    """
    from sklearn.preprocessing import label_binarize
    from sklearn.metrics import roc_curve, auc
    
    # Binarize the labels
    y_bin = label_binarize(y_true, classes=range(len(labels)))
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for i in range(len(labels)):
        if y_pred_proba.shape[1] > i:
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_pred_proba[:, i])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, lw=2, label=f'{labels[i]} (AUC={roc_auc:.3f})')
    
    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (One-vs-Rest)")
    ax.legend(loc='lower right')
    fig.tight_layout()
    return fig


def plot_cv_scores(cv_scores: Dict[str, List[float]]):
    """
    Plot cross-validation scores comparison for multiple models.
    cv_scores: {'model_name': [cv_fold_1, cv_fold_2, ...], ...}
    """
    df_cv = pd.DataFrame(cv_scores)
    fig, ax = plt.subplots(figsize=(10, 5))
    
    positions = range(len(cv_scores))
    bp = ax.boxplot(df_cv.values, labels=df_cv.columns, patch_artist=True)
    
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
    
    ax.set_ylabel("CV Score")
    ax.set_title("Cross-Validation Scores Distribution")
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    
    # Calculate statistics
    stats = {}
    for model in cv_scores:
        scores = cv_scores[model]
        stats[model] = {
            'mean': np.mean(scores),
            'std': np.std(scores),
            'min': np.min(scores),
            'max': np.max(scores)
        }
    
    return fig, stats