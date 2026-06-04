"""Evaluation and plotting utilities."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

try:
    from .utils import ensure_dir, save_json
except ImportError:  # pragma: no cover
    from utils import ensure_dir, save_json


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray, output_dir: str | Path) -> dict:
    """Evaluate a trained binary model and save metrics and plots."""
    output_path = ensure_dir(output_dir)
    probabilities = model.predict(X_test).ravel()
    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
    }

    save_json(metrics, output_path / "metrics.json")

    report = classification_report(
        y_test,
        predictions,
        target_names=["Benign", "DDoS"],
        zero_division=0,
    )
    with (output_path / "classification_report.txt").open("w", encoding="utf-8") as file:
        file.write(report)

    matrix = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Benign", "DDoS"],
        yticklabels=["Benign", "DDoS"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path / "confusion_matrix.png", dpi=300)
    plt.close()

    fpr, tpr, _ = roc_curve(y_test, probabilities)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"ROC-AUC = {metrics['roc_auc']:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path / "roc_curve.png", dpi=300)
    plt.close()

    return metrics


def plot_convergence_curve(convergence_curve: list[float], output_dir: str | Path) -> None:
    """Save the BGHHO convergence plot."""
    output_path = ensure_dir(output_dir)
    plt.figure(figsize=(7, 5))
    plt.plot(range(1, len(convergence_curve) + 1), convergence_curve, marker="o")
    plt.xlabel("Iteration")
    plt.ylabel("Best Fitness")
    plt.title("BGHHO Convergence Curve")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path / "convergence_curve.png", dpi=300)
    plt.close()


def plot_training_history(history, output_dir: str | Path) -> None:
    """Save training accuracy and loss plots."""
    output_path = ensure_dir(output_dir)
    history_data = history.history

    plt.figure(figsize=(7, 5))
    plt.plot(history_data.get("accuracy", []), label="Training Accuracy")
    plt.plot(history_data.get("val_accuracy", []), label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path / "training_accuracy.png", dpi=300)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.plot(history_data.get("loss", []), label="Training Loss")
    plt.plot(history_data.get("val_loss", []), label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path / "training_loss.png", dpi=300)
    plt.close()
