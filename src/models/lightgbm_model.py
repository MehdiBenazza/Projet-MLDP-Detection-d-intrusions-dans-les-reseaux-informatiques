"""LightGBM.

Responsable : Personne 2
"""
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from src import config
from src.data.split import to_binary
from src.evaluation.metrics import evaluate

N_ITER = 10  # nombre de combinaisons testées
PARAMS = {
    "num_leaves": [15, 31, 63, 127],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "n_estimators": [100, 200, 400],
    "min_child_samples": [5, 10, 20, 50, 100],
}


def train(X_train, y_train, task, strata=None):
    """Entraîne le modèle. task : 'binary' ou 'multiclass'.
    strata : labels multiclasses pour stratifier les folds (défaut : y_train).
    Retourne la recherche ajustée (best_estimator_, best_params_, cv_results_)."""
    folds = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    splits = list(folds.split(X_train, y_train if strata is None else strata))
    model = LGBMClassifier(class_weight="balanced", random_state=config.RANDOM_STATE,
                           n_jobs=-1, deterministic=True, force_row_wise=True, verbose=-1)
    search = RandomizedSearchCV(model, PARAMS, n_iter=N_ITER, scoring=config.SCORING[task],
                                cv=splits, random_state=config.RANDOM_STATE,
                                error_score="raise", verbose=2)
    return search.fit(X_train, y_train)


def load(name):
    return pd.read_parquet(config.PROCESSED_DIR / f"{name}.parquet")


def plot_importance(model, name):
    gain = pd.Series(model.booster_.feature_importance("gain"),
                     index=model.booster_.feature_name())
    gain.nlargest(20).sort_values().plot(kind="barh", figsize=(9, 7))
    plt.title(f"Importance (gain) : {name}")
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / f"{name}_importance.png", dpi=150)
    plt.close()


def main():
    config.RESULTS_DIR.mkdir(exist_ok=True)
    y_train_multi = load("y_train")[config.TARGET]
    y_test_multi = load("y_test")[config.TARGET]
    runs = []

    # 1. optimisation sur le train uniquement (validation croisée)
    for task in config.SCORING:
        for variant in config.VARIANTS:
            name = f"lightgbm_{task}_{variant}"
            print(name, flush=True)
            y = to_binary(y_train_multi) if task == "binary" else y_train_multi
            start = time.time()
            search = train(load(f"X_train_{variant}"), y, task, strata=y_train_multi)
            runs.append((task, variant, search, time.time() - start))
            pd.DataFrame(search.cv_results_).to_csv(
                config.RESULTS_DIR / f"{name}_cv.csv", index=False)
            (config.RESULTS_DIR / f"{name}_params.json").write_text(
                json.dumps(search.best_params_, indent=2))
            joblib.dump(search.best_estimator_, config.RESULTS_DIR / f"{name}.joblib")

    # 2. test final, une fois toute l'optimisation terminée
    rows = []
    for task, variant, search, search_time in runs:
        model = search.best_estimator_
        y_test = to_binary(y_test_multi) if task == "binary" else y_test_multi
        pred = model.predict(load(f"X_test_{variant}"))
        scores = evaluate(y_test, pred, "lightgbm", task, variant, search.refit_time_)
        plot_importance(model, f"lightgbm_{task}_{variant}")
        rows.append({"task": task, "variant": variant,
                     "cv_f1": search.best_score_,
                     "cv_f1_std": search.cv_results_["std_test_score"][search.best_index_],
                     **{f"test_{k}": scores[k]
                        for k in ("accuracy", "precision", "recall", "f1")},
                     "train_time_s": search.refit_time_, "search_time_s": search_time})

    table = pd.DataFrame(rows)
    # modèle retenu par tâche : meilleur score de validation (jamais le test)
    table["selected"] = table["cv_f1"] == table.groupby("task")["cv_f1"].transform("max")
    table.to_csv(config.RESULTS_DIR / "lightgbm_summary.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
