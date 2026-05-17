"""
Additional visualization functions for advanced analytics and comparisons.
These complement metrics_loader.py with ROC, PR curves, radar charts, learning curves, etc.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_curve, average_precision_score
from sklearn.metrics import precision_recall_fscore_support, roc_curve, auc
from sklearn.preprocessing import label_binarize


def plot_precision_recall_curve(y_true: np.ndarray, y_pred_proba: np.ndarray, labels: list):
    """
    Plot Precision-Recall curves for multi-class (One-vs-Rest approach).
    Returns figure.
    """
    # Binarize the labels
    y_bin = label_binarize(y_true, classes=range(len(labels)))
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for i in range(len(labels)):
        if y_pred_proba.shape[1] > i:
            precision, recall, _ = precision_recall_curve(y_bin[:, i], y_pred_proba[:, i])
            ap = average_precision_score(y_bin[:, i], y_pred_proba[:, i])
            ax.plot(recall, precision, lw=2, label=f'{labels[i]} (AP={ap:.3f})')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves (One-vs-Rest)")
    ax.legend(loc='best', fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_per_class_metrics_heatmap(y_true: list, y_pred: list, labels: list):
    """
    Create heatmap of per-class precision, recall, F1.
    Returns figure.
    """
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, 
                                                                labels=range(len(labels)), 
                                                                zero_division=0, average=None)
    
    metrics_data = np.array([precision, recall, f1]).T
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(metrics_data, annot=True, fmt=".3f", cmap="RdYlGn", vmin=0, vmax=1,
                xticklabels=["Precision", "Recall", "F1"], yticklabels=labels,
                ax=ax, cbar_kws={"label": "Score"})
    ax.set_title("Per-Class Metrics Heatmap")
    fig.tight_layout()
    return fig


def plot_model_radar_chart(metrics_df: pd.DataFrame):
    """
    Create radar/spider chart comparing all models across metrics.
    Returns figure.
    """
    categories = ["Accuracy", "Precision", "Recall", "F1-Score"]
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]  # Complete the circle
    
    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(projection='polar'))
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(metrics_df)))
    
    for idx, (_, row) in enumerate(metrics_df.iterrows()):
        values = [row['accuracy'], row['precision'], row['recall'], row['f1']]
        values += values[:1]  # Complete the circle
        ax.plot(angles, values, 'o-', linewidth=2, label=row['model'], color=colors[idx])
        ax.fill(angles, values, alpha=0.15, color=colors[idx])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 1)
    ax.set_title("Model Performance Radar Chart", pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)
    ax.grid(True)
    
    fig.tight_layout()
    return fig


def plot_confusion_matrix_detailed(y_true: list, y_pred: list, labels: list):
    """
    Enhanced confusion matrix with percentages and better coloring.
    Returns figure.
    """
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Plot normalized heatmap
    sns.heatmap(cm_normalized, annot=False, fmt=".2%", cmap="Blues", ax=ax,
                xticklabels=labels, yticklabels=labels, cbar_kws={"label": "Normalized Count"})
    
    # Overlay raw counts
    for i in range(len(labels)):
        for j in range(len(labels)):
            text = ax.text(j + 0.5, i + 0.7, f'{cm[i, j]}\n({cm_normalized[i, j]:.1%})',
                          ha="center", va="center", color="black", fontsize=8, weight='bold')
    
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix (Count & Percentage)")
    fig.tight_layout()
    return fig


def plot_training_time_comparison(training_times: dict):
    """
    Bar chart comparing training time across models.
    Returns figure.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    
    models = list(training_times.keys())
    times = list(training_times.values())
    
    bars = ax.barh(models, times, color='coral', edgecolor='black', alpha=0.7)
    
    # Add value labels
    for i, (bar, time) in enumerate(zip(bars, times)):
        ax.text(time, i, f' {time:.2f}s', va='center')
    
    ax.set_xlabel("Training Time (seconds)")
    ax.set_title("Model Training Time Comparison")
    ax.grid(axis='x', alpha=0.3)
    
    fig.tight_layout()
    return fig


def plot_learning_curves(train_sizes: list, train_scores: list, 
                        val_scores: list, model_name: str = "Model"):
    """
    Plot learning curves showing train vs validation performance across dataset sizes.
    Returns figure.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    
    ax.plot(train_sizes, train_scores, 'o-', label='Train Score', linewidth=2, markersize=6)
    ax.plot(train_sizes, val_scores, 'o-', label='Validation Score', linewidth=2, markersize=6)
    
    ax.fill_between(train_sizes, train_scores, val_scores, alpha=0.2)
    
    ax.set_xlabel("Training Set Size")
    ax.set_ylabel("Score")
    ax.set_title(f"Learning Curve - {model_name}")
    ax.legend(loc='best')
    ax.grid(alpha=0.3)
    
    fig.tight_layout()
    return fig


def plot_model_metrics_bars(metrics_df: pd.DataFrame):
    """
    Side-by-side bar chart for all metrics across models.
    Returns figure.
    """
    x = np.arange(len(metrics_df))
    width = 0.2
    
    fig, ax = plt.subplots(figsize=(12, 5))
    
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for i, metric in enumerate(metrics):
        offset = width * (i - 1.5)
        ax.bar(x + offset, metrics_df[metric], width, label=metric.capitalize(), color=colors[i], alpha=0.8)
    
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Metrics Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_df['model'], rotation=45, ha='right')
    ax.legend()
    ax.set_ylim([0.9, 1.0])
    ax.grid(axis='y', alpha=0.3)
    
    fig.tight_layout()
    return fig
