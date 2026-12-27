"""Multi-Layer Perceptron (Keras).
"""
import time

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras

from src import config


def train(X_train, y_train, task):
    """Entraîne le modèle. task : 'binary' ou 'multiclass'.
    Optimiser par cross-validation, avec early stopping et poids de classes."""
    
# Configurations comparées par cross-validation
GRID = [
    {"layers": (64, 32), "dropout": 0.2, "learning_rate": 1e-3},
    {"layers": (128, 64), "dropout": 0.2, "learning_rate": 1e-3},
    {"layers": (128, 64, 32), "dropout": 0.3, "learning_rate": 5e-4},
]
EPOCHS = 50
BATCH_SIZE = 512
PATIENCE = 5


def build(n_features, n_classes, params):
    """Construit et compile le réseau."""
    model = keras.Sequential([keras.Input(shape=(n_features,))])
    for units in params["layers"]:
        model.add(keras.layers.Dense(units, activation="relu"))
        model.add(keras.layers.Dropout(params["dropout"]))
    model.add(keras.layers.Dense(n_classes, activation="softmax"))
    model.compile(
        optimizer=keras.optimizers.Adam(params["learning_rate"]),
        loss="sparse_categorical_crossentropy",
    )
    return model


def fit(X, y, n_classes, params):
    """Entraîne avec early stopping sur 10 % de validation et poids de classes."""
    keras.utils.set_random_seed(config.RANDOM_STATE)
    # stratification impossible si une classe n'a qu'un seul exemple
    stratify = y if np.bincount(y).min() >= 2 else None
    X_fit, X_val, y_fit, y_val = train_test_split(
        X, y, test_size=0.1, stratify=stratify, random_state=config.RANDOM_STATE
    )
    # racine carrée : adoucit les poids énormes des classes très rares
    present = np.unique(y_fit)
    weights = np.sqrt(compute_class_weight("balanced", classes=present, y=y_fit))

    model = build(X.shape[1], n_classes, params)
    model.fit(
        X_fit, y_fit,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=dict(zip(present.tolist(), weights.tolist())),
        callbacks=[keras.callbacks.EarlyStopping(
            patience=PATIENCE, restore_best_weights=True
        )],
        verbose=0,
    )
    return model


def predict_codes(model, X):
    return model.predict(X, batch_size=4096, verbose=0).argmax(axis=1)


class MLP:
    """Réseau entraîné ; predict() rend les labels d'origine."""

    def __init__(self, model, encoder, params, cv_score, train_time):
        self.model = model
        self.encoder = encoder
        self.params = params
        self.cv_score = cv_score
        self.train_time = train_time  # entraînement final, sans la cross-validation

    def predict(self, X):
        X = np.asarray(X, dtype="float32")
        return self.encoder.inverse_transform(predict_codes(self.model, X))


def train(X_train, y_train, task):
    """Choisit la meilleure configuration par cross-validation, puis
    réentraîne sur tout le train. task : 'binary' ou 'multiclass'."""
    X = np.asarray(X_train, dtype="float32")
    encoder = LabelEncoder()
    y = encoder.fit_transform(np.ravel(y_train))
    n_classes = len(encoder.classes_)
    average = "binary" if task == "binary" else "macro"
    folds = StratifiedKFold(
        config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )

    best_score, best_params = -1.0, None
    for params in GRID:
        scores = []
        for train_idx, val_idx in folds.split(X, y):
            model = fit(X[train_idx], y[train_idx], n_classes, params)
            scores.append(f1_score(
                y[val_idx], predict_codes(model, X[val_idx]),
                average=average, zero_division=0,
            ))
        score = float(np.mean(scores))
        print(f"{params} -> F1 = {score:.4f}")
        if score > best_score:
            best_score, best_params = score, params

    start = time.perf_counter()
    model = fit(X, y, n_classes, best_params)
    return MLP(model, encoder, best_params, best_score, time.perf_counter() - start)
