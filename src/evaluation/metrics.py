"""Métriques communes aux trois modèles.

Responsable : Personne 3
"""
import json

import matplotlib

matplotlib.use("Agg")  # enregistre les figures sans ouvrir de fenêtre
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src import config


def evaluate(y_true, y_pred, model_name, task, variant, train_time):
    """Calcule les métriques d'une configuration et les enregistre.

    task : 'binary' (labels 0 = BENIGN, 1 = ATTACK) ou 'multiclass'.
    variant : 'nopca' ou 'pca'. train_time : en secondes.
    """
    labels = sorted(set(y_true) | set(y_pred))
    # binaire : scores de la classe ATTACK ; multiclasse : moyenne macro
    average = "binary" if task == "binary" else "macro"
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=average, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    results = {
        "model": model_name,
        "task": task,
        "variant": variant,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "train_time": float(train_time),
        "per_class": classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        ),
        "labels": [str(label) for label in labels],
        "confusion_matrix": matrix.tolist(),
    }

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    name = f"{model_name}_{task}_{variant}"
    path = config.RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    size = max(5, len(labels) * 0.8)
    fig, ax = plt.subplots(figsize=(size, size))
    ConfusionMatrixDisplay(matrix, display_labels=labels).plot(
        ax=ax, xticks_rotation=90, colorbar=False, values_format="d"
    )
    ax.set_title(name)
    fig.savefig(config.RESULTS_DIR / f"{name}.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    return results
