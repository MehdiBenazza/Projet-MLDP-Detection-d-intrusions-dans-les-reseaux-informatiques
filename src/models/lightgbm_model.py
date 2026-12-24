"""LightGBM.

Responsable : Personne 2
"""
from src import config


def train(X_train, y_train, task):
    """Entraîne le modèle. task : 'binary' ou 'multiclass'.
    Optimiser par cross-validation et gérer le déséquilibre."""
    raise NotImplementedError("À compléter")
