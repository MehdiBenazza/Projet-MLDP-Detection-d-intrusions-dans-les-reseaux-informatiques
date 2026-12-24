"""Métriques communes aux trois modèles.

Responsable : Personne 3
"""
from src import config


def evaluate(y_true, y_pred, model_name, task, variant, train_time):
    """Calcule accuracy, precision, recall, F1 et matrice de confusion, puis
    enregistre le tout dans RESULTS_DIR."""
    raise NotImplementedError("À compléter")
