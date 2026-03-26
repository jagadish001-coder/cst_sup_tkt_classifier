import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score
)

LABELS = ['Technical', 'Billing', 'Account', 'General']


def print_report(y_true, y_pred, model_name):
    """Print classification report for a model."""
    print(f"\n{'='*40}")
    print(f"  {model_name}")
    print(f"{'='*40}")
    print(classification_report(y_true, y_pred, target_names=LABELS))


def get_f1(y_true, y_pred):
    """Return macro F1 score."""
    return f1_score(y_true, y_pred, average='macro')


def plot_f1_comparison(results: dict):
    """
    Bar chart comparing macro F1 scores across models.
    results = {'Model Name': f1_score, ...}
    """
    models = list(results.keys())
    scores = list(results.values())

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh(models, scores, color=['#4C72B0', '#55A868', '#C44E52'])
    ax.set_xlim(0, 1.0)
    ax.set_xlabel('Macro F1 Score')
    ax.set_title('Model Comparison — Macro F1')

    # Add score labels on bars
    for bar, score in zip(bars, scores):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f'{score:.2f}', va='center', fontsize=11)

    plt.tight_layout()
    return fig


def plot_confusion_matrix(y_true, y_pred, model_name):
    """Heatmap confusion matrix for a model."""
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=LABELS, yticklabels=LABELS, ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(f'Confusion Matrix — {model_name}')
    plt.tight_layout()
    return fig