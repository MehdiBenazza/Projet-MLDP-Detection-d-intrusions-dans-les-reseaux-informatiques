"""Vérifie les fonctions de la Personne 2 sur clean_data.parquet.

Lancer depuis la racine : python -m tests.check_person2
Tout est écrit dans un dossier temporaire : data/ et results/ ne sont pas modifiés.
Les scores de ce test rapide ne sont pas des résultats du projet.
"""
import pathlib
import shutil
import tempfile

import numpy as np
import pandas as pd

from src import config

DATA = config.PROCESSED_DIR / "clean_data.parquet"
TMP = pathlib.Path(tempfile.mkdtemp())
config.PROCESSED_DIR, config.RESULTS_DIR = TMP / "processed", TMP / "results"

from src.data.preprocess import preprocess
from src.data.split import split_and_sample, to_binary
from src.models import lightgbm_model as lgbm

failures = []


def check(name, condition):
    print(("PASS  " if condition else "FAIL  ") + name, flush=True)
    if not condition:
        failures.append(name)


def load(name):
    return pd.read_parquet(config.PROCESSED_DIR / f"{name}.parquet")


df = pd.read_parquet(DATA)
print("Data:", df.shape, "| classes:", df[config.TARGET].nunique())
check("Label column exists, no missing label",
      config.TARGET in df and df[config.TARGET].notna().all())
check("all features are numeric",
      df.drop(columns=config.TARGET).dtypes.map(pd.api.types.is_numeric_dtype).all())

# split_and_sample et to_binary
X_train, X_test, y_train, y_test = split_and_sample(df)
n_test = int(np.ceil(len(df) * config.TEST_SIZE))
check(f"train has {len(X_train)} rows",
      len(X_train) == min(config.TRAIN_SAMPLES, len(df) - n_test))
check("test has 20% of the rows", len(X_test) == n_test)
check("train and test do not overlap", X_train.index.intersection(X_test.index).empty)
check("labels aligned with features",
      y_train.index.equals(X_train.index) and y_test.index.equals(X_test.index))
check("binary labels are 0 = BENIGN, 1 = attack",
      np.array_equal(to_binary(y_train).to_numpy(), (y_train != "BENIGN").to_numpy()))

# preprocess
preprocess(X_train, X_test, y_train, y_test)
for variant in config.VARIANTS:
    a, b = load(f"X_train_{variant}"), load(f"X_test_{variant}")
    check(f"{variant}: no NaN or infinite value",
          np.isfinite(a.to_numpy()).all() and np.isfinite(b.to_numpy()).all())
    check(f"{variant}: same columns and row order",
          list(a.columns) == list(b.columns)
          and a.index.equals(X_train.index) and b.index.equals(X_test.index))
    check(f"{variant}: train is standardized/centred", np.abs(a.mean()).max() < 0.01)
check("PCA has 11 components", load("X_train_pca").shape[1] == config.PCA_COMPONENTS)
check("saved labels match",
      load("y_train")[config.TARGET].equals(y_train)
      and load("y_test")[config.TARGET].equals(y_test))

# train, load, evaluate, plot_importance, main : version réduite pour aller vite
config.TRAIN_SAMPLES, lgbm.N_ITER = 20_000, 1
preprocess(*split_and_sample(df))
del df
lgbm.main()
summary = pd.read_csv(config.RESULTS_DIR / "lightgbm_summary.csv")
check("4 configurations trained and evaluated", len(summary) == 4)
check("one selected model per task", summary.groupby("task")["selected"].sum().ge(1).all())
for task in config.SCORING:
    for variant in config.VARIANTS:
        name = f"lightgbm_{task}_{variant}"
        check(f"{name}: all output files", all(
            (config.RESULTS_DIR / f"{name}{end}").exists() for end in
            (".json", ".png", ".joblib", "_cv.csv", "_params.json", "_importance.png")))

shutil.rmtree(TMP, ignore_errors=True)
print("\nALL CHECKS PASSED" if not failures else f"\n{len(failures)} FAILED: {failures}")
