"""Logistic Regression (référence).

Responsable : Personne 1
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             precision_recall_fscore_support)

from src import config
from src.evaluation.metrics import evaluate


def train(X_train, y_train, task):
    """Entraîne le modèle. task : 'binary' ou 'multiclass'."""
    if task not in config.SCORING:
        raise ValueError(f"Tâche inconnue : {task}")
    model = LogisticRegression(class_weight="balanced", max_iter=2000,
                               random_state=config.RANDOM_STATE)
    return model.fit(X_train, y_train)


def load_data(variant):
    """Fichiers de preprocess.py ; à défaut, ancien fichier local prepare.npz."""
    folder = config.PROCESSED_DIR
    if (folder / f"X_train_{variant}.parquet").exists():
        X_train, X_test = [pd.read_parquet(folder / f"X_{s}_{variant}.parquet")
                           for s in ("train", "test")]
        y_train, y_test = [pd.read_parquet(folder / f"y_{s}.parquet").iloc[:, 0].to_numpy(dtype=str)
                           for s in ("train", "test")]
    else:
        d = np.load(folder / "prepare.npz")
        prefix = "X" if variant == "nopca" else "P"
        X_train, X_test = d[f"{prefix}_train"], d[f"{prefix}_test"]
        y_train, y_test = d["y_train"], d["y_test"]
    return X_train, X_test, y_train, y_test


def local_report(y_test, pred, model, task, variant, duration):
    """Utilisé tant que evaluate() (Personne 3) n'est pas écrite."""
    average = "binary" if task == "binary" else "macro"
    p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average=average, zero_division=0)
    row = {"task": task, "variant": variant, "accuracy": accuracy_score(y_test, pred),
           "precision": p, "recall": r, "f1": f1, "train_time_s": round(duration, 1),
           "iterations": int(model.n_iter_.max())}
    fig, ax = plt.subplots(figsize=(13, 11) if task == "multiclass" else (6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, ax=ax, xticks_rotation=90,
        normalize="true" if task == "multiclass" else None,
        values_format=".2f" if task == "multiclass" else "d")
    ax.set_title(f"Logistic Regression {task} {variant}")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / f"logreg_cm_{task}_{variant}.png", dpi=150)
    plt.close(fig)
    return row


def main():
    config.RESULTS_DIR.mkdir(exist_ok=True)
    rows = []
    for task in config.SCORING:
        for variant in config.VARIANTS:
            X_train, X_test, y_train, y_test = load_data(variant)
            if task == "binary":  # 1 = attaque, dérivé du label multiclasse
                y_train = (y_train != "BENIGN").astype(int)
                y_test = (y_test != "BENIGN").astype(int)
            print(f"{task} {variant} : entraînement...", flush=True)
            start = time.time()
            model = train(X_train, y_train, task)
            duration = time.time() - start
            pred = model.predict(X_test)
            try:
                evaluate(y_test, pred, "logistic_regression", task, variant, duration)
            except NotImplementedError:
                rows.append(local_report(y_test, pred, model, task, variant, duration))
    if rows:
        table = pd.DataFrame(rows)
        table.to_csv(config.RESULTS_DIR / "logistic_regression.csv", index=False)
        print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
