"""Evaluation and metrics persistence helpers."""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix


def evaluate_classifier(model, x_test, y_test, categorical_labels=False):
    """Evaluate a classifier and return loss, accuracy, predictions, and confusion matrix."""
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    predictions = np.argmax(model.predict(x_test, verbose=0), axis=1)
    true_labels = np.argmax(y_test, axis=1) if categorical_labels else np.asarray(y_test).reshape(-1)
    matrix = confusion_matrix(true_labels, predictions)
    report = classification_report(true_labels, predictions, output_dict=True, zero_division=0)
    return {
        "loss": float(loss),
        "accuracy": float(accuracy),
        "predictions": predictions,
        "true_labels": true_labels,
        "confusion_matrix": matrix,
        "classification_report": report,
    }


def save_metrics(metrics, path: Path) -> None:
    """Save JSON-serializable metrics to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_metrics = {}
    for key, value in metrics.items():
        if isinstance(value, np.ndarray):
            clean_metrics[key] = value.tolist()
        else:
            clean_metrics[key] = value
    path.write_text(json.dumps(clean_metrics, indent=2), encoding="utf-8")
